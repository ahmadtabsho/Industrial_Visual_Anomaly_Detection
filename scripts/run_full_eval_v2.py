"""
Full evaluation — all 4 methods across MVTec AD, VisA, BTAD.
2026-05-30  (fast/demo run — reduced budget for learning purposes)

Run from project root:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_full_eval_v2.py

Results saved incrementally → results/full_eval_2026-05-30_fast.json  (resumable).
Already-completed (method, dataset, category) triples are skipped automatically.

GPU: RTX 4060 Laptop 8 GB
Fast-run budget (all results are directional — not comparable to paper numbers):
  KAIST Dual-KD : 500 iters,  img=448->392  (~3 min/cat × 30 = ~1.5 h)
  GCAFlow       : 2 epochs,   img=256  (~1 min/cat × 30 = ~30 min)
  UniAS         : 5 epochs,   img=224  (~2 min/cat × 30 = ~1 h)
  PA-CLIP       : zero-shot             (~5 min total)
  Total estimate: ~3 hours

Paper hyperparameters kept (optimizer, LR, loss, backbone, scheduler):
  KAIST : resize=448 crop=392 (paper), AdamW+AMSGrad lr=2e-3 wd=1e-4 eps=1e-10, CosAnn
  GCAFlow: img=256 (paper:512), Adam lr=1e-4 wd=1e-5, CosAnn
  UniAS  : img=224, EfficientNet-B4, AdamW lr=1e-4, CosAnn
  PA-CLIP: ViT-L-14-336, zero-shot, scales=(1,3,5), normal_ratio=0.10
"""

import sys, os, json, gc, time, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DATE   = '2026-05-30'

# ── Colab-configurable settings (environment variables; sensible defaults) ──────
def _env(name, default=None):
    v = os.environ.get(name)
    return v if (v is not None and v != '') else default
def _env_int(name, default):
    try: return int(_env(name, default))
    except (TypeError, ValueError): return default
def _env_float(name, default):
    try: return float(_env(name, default))
    except (TypeError, ValueError): return default
def _env_list(name, default=None):
    v = _env(name, None)
    return [x.strip() for x in v.split(',') if x.strip()] if v else default

RESULTS_PATH = _env('EVAL_RESULTS_PATH', f'results/full_eval_{DATE}_fast.json')
SEL_DATASETS = _env_list('EVAL_DATASETS')     # subset of {MVTec AD, VisA, BTAD}; None = all
SEL_METHODS  = _env_list('EVAL_METHODS')      # subset of method names; None = all
SEL_CATS     = _env_list('EVAL_CATEGORIES')   # explicit category whitelist; None = all
MAX_CATS     = _env_int('EVAL_MAX_CATS', 0)   # >0 = keep first N categories per dataset
# per-method training budgets (override the demo defaults below)
KAIST_NITER    = _env_int('KAIST_NITER',    500)
GCAFLOW_EPOCHS = _env_int('GCAFLOW_EPOCHS', 2)
UNIAS_EPOCHS   = _env_int('UNIAS_EPOCHS',   5)
KAIST_IMG      = _env_int('KAIST_IMG',   392)  # center-crop size (paper: 392)
KAIST_RESIZE   = _env_int('KAIST_RESIZE', 448)  # resize-before-crop (paper: 448)
GCAFLOW_IMG    = _env_int('GCAFLOW_IMG', 256)
UNIAS_IMG      = _env_int('UNIAS_IMG',   224)
# per-method optimiser hyperparameters (paper defaults; override via env)
KAIST_LR       = _env_float('KAIST_LR',   2e-3)
GCAFLOW_LR     = _env_float('GCAFLOW_LR',  1e-4)
UNIAS_LR       = _env_float('UNIAS_LR',    1e-4)
KAIST_BATCH    = _env_int('KAIST_BATCH',   4)
GCAFLOW_BATCH  = _env_int('GCAFLOW_BATCH', 4)
UNIAS_BATCH    = _env_int('UNIAS_BATCH',   4)
# gradient accumulation: physical_batch × accum = effective batch (match paper)
KAIST_ACCUM    = _env_int('KAIST_ACCUM',   2)  # 4×2 = 8  (paper: 8)

# ── Dataset catalogs ──────────────────────────────────────────────────────────
from src.data.mvtec import MVTecDataset, MVTEC_CATEGORIES
from src.data.visa  import VisADataset,  VISA_CATEGORIES
from src.data.btad  import BTADDataset,  BTAD_CATEGORIES
from src.data       import get_dataloader

def _filter_cats(cats):
    cats = list(cats)
    if SEL_CATS: cats = [c for c in cats if c in SEL_CATS]
    if MAX_CATS and MAX_CATS > 0: cats = cats[:MAX_CATS]
    return cats

DATASETS = [
    ('MVTec AD', MVTEC_CATEGORIES, 'datasets/mvtec-ad',               MVTecDataset),
    ('VisA',     VISA_CATEGORIES,  'datasets/VisA_anomaly_detection',  VisADataset),
    ('BTAD',     BTAD_CATEGORIES,  'datasets/BTAD',                    BTADDataset),
]
# Apply Colab subset selection (datasets + categories)
DATASETS = [
    (name, _filter_cats(cats), root, cls)
    for (name, cats, root, cls) in DATASETS
    if (SEL_DATASETS is None or name in SEL_DATASETS)
]

# ── Results I/O ───────────────────────────────────────────────────────────────
def load_results():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return {}

def save_results(results):
    os.makedirs('results', exist_ok=True)
    with open(RESULTS_PATH, 'w') as f:
        json.dump(results, f, indent=2)

def already_done(results, method, dataset, category):
    return results.get(method, {}).get(dataset, {}).get(category) is not None

def record(results, method, dataset, category, r):
    results.setdefault(method, {}).setdefault(dataset, {})[category] = {
        'image_auroc': round(r.image_auroc, 2),
        'pixel_auroc': round(r.pixel_auroc, 2),
        'au_pro':      round(r.au_pro,      2),
        'pap':         round(r.pap,         2),
        'dsc':         round(r.dsc,         2),
        'seg_f1':      round(r.seg_f1,      2),
        'throughput':  round(r.throughput,  1),
    }

# ── Evaluation harness ────────────────────────────────────────────────────────
from src.metrics.evaluation import evaluate_all

def evaluate_model(model, test_loader, method_name, dataset_name, category):
    model.eval()
    lbls, iscores, mks, smaps = [], [], [], []
    t0 = time.time(); n = 0
    with torch.no_grad():
        for imgs, lbl, msk, _ in tqdm(test_loader, desc='  eval', leave=False):
            imgs = imgs.to(DEVICE)
            sc, sm = model.predict(imgs)
            lbls.append(lbl.numpy())
            iscores.append(sc.cpu().numpy())
            mks.append(msk.squeeze(1).numpy())
            smaps.append(sm.squeeze(1).cpu().numpy())
            n += imgs.shape[0]
    tput = n / (time.time() - t0)
    return evaluate_all(
        method_name, dataset_name, category,
        np.concatenate(lbls), np.concatenate(iscores),
        np.concatenate(mks),  np.concatenate(smaps),
        throughput=tput, aupro_thresholds=100,
    )

def free_gpu(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def save_trainable(model, path):
    """Save ONLY trainable params (drops frozen backbone/teacher) → ~100× smaller
    than a full state_dict. Reload with model.load_state_dict(sd, strict=False)."""
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = {k: v for k, v in model.state_dict().items() if k in trainable}
    torch.save(sd, path)

def print_summary(results):
    for method, ds_dict in sorted(results.items()):
        for ds, cat_dict in sorted(ds_dict.items()):
            vals = list(cat_dict.values())
            if not vals:
                continue
            m_auroc = np.mean([v['image_auroc'] for v in vals])
            m_pap   = np.mean([v['pap']         for v in vals])
            m_pro   = np.mean([v['au_pro']       for v in vals])
            m_f1    = np.mean([v['seg_f1']       for v in vals])
            print(f'  [{method}] {ds} ({len(vals)} cats): '
                  f'AUROC={m_auroc:.1f}  AU-PRO={m_pro:.1f}  pAP={m_pap:.1f}  SegF1={m_f1:.1f}')


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 1: KAIST Dual-KD
# Paper: arXiv:2509.24448
# resize=448 → crop=392, AdamW+AMSGrad lr=2e-3 wd=1e-4 eps=1e-10, batch=8, 5k iters
# ══════════════════════════════════════════════════════════════════════════════
def run_kaist(results):
    import torchvision.transforms as T
    from src.models.kaist_dual_kd.model import KAISTDualKD

    IMG    = KAIST_IMG     # center-crop size (paper: 392). Override via env KAIST_IMG.
    RESIZE = KAIST_RESIZE  # resize before crop (paper: 448). Override via env KAIST_RESIZE.
    N_ITER = KAIST_NITER   # default 500 (paper: 5,000). Override via env KAIST_NITER.
    ACCUM  = KAIST_ACCUM   # batch=4 × ACCUM=2 → effective batch=8 (paper: 8)
    METHOD = 'KAIST Dual-KD'

    # Paper: industrial images resized to 448×448, then center-cropped to 392×392.
    dinov2_transform = T.Compose([
        T.Resize((RESIZE, RESIZE), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(IMG),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    for ds_name, categories, root, DatasetClass in DATASETS:
        for cat in categories:
            if already_done(results, METHOD, ds_name, cat):
                print(f'  SKIP {ds_name}/{cat}')
                continue
            print(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                tr_ds = DatasetClass(root=root, category=cat, split='train',
                                     img_size=IMG, mask_size=IMG,
                                     transform=dinov2_transform)
                te_ds = DatasetClass(root=root, category=cat, split='test',
                                     img_size=IMG, mask_size=IMG,
                                     transform=dinov2_transform)
                tr_ld = get_dataloader(tr_ds, batch_size=KAIST_BATCH, shuffle=True,  num_workers=4)
                te_ld = get_dataloader(te_ds, batch_size=KAIST_BATCH, shuffle=False, num_workers=4)

                model = KAISTDualKD(img_size=IMG, drop_rate=0.2).to(DEVICE)
                # Paper: StableAdamW + AMSGrad. PyTorch AdamW with amsgrad=True is equivalent.
                opt = optim.AdamW(
                    model.get_student_params(),
                    lr=KAIST_LR, weight_decay=1e-4, eps=1e-10, amsgrad=True,
                )
                sched = optim.lr_scheduler.CosineAnnealingLR(opt, N_ITER, eta_min=1e-6)
                train_iter = iter(tr_ld)

                model.train()
                for step in tqdm(range(N_ITER), desc=f'  train {cat}', leave=False):
                    opt.zero_grad()
                    for _ in range(ACCUM):  # gradient accumulation → effective batch
                        try:
                            imgs, _, _, _ = next(train_iter)
                        except StopIteration:
                            train_iter = iter(tr_ld)
                            imgs, _, _, _ = next(train_iter)
                        imgs = imgs.to(DEVICE)
                        out = model(imgs)
                        (out['loss'] / ACCUM).backward()
                    torch.nn.utils.clip_grad_norm_(model.get_student_params(), 1.0)
                    opt.step()
                    sched.step()

                ckpt_dir = f'results/kaist/{ds_name.replace(" ","_")}/{cat}'
                os.makedirs(ckpt_dir, exist_ok=True)
                save_trainable(model, f'{ckpt_dir}/ckpt_final.pt')

                r = evaluate_model(model, te_ld, METHOD, ds_name, cat)
                print(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}'
                      f'  pAP={r.pap:.1f}  SegF1={r.seg_f1:.1f}  {r.throughput:.0f}img/s')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)
                free_gpu(model, opt, sched)
            except Exception:
                print(f'  ERROR {ds_name}/{cat}:')
                traceback.print_exc()
                free_gpu()


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 2: GCAFlow
# Paper: Sensors 2025, doi:10.3390/s25103205
# img=512, Adam lr=1e-4 wd=1e-5, batch=16 (4+ACCUM4 here), 10 epochs
# ══════════════════════════════════════════════════════════════════════════════
def run_gcaflow(results):
    from src.models.gca_flow.model import GCAFlow

    IMG        = GCAFLOW_IMG     # default 256 (paper: 512). Override via env GCAFLOW_IMG.
    N_EPOCHS   = GCAFLOW_EPOCHS  # default 2 (paper: 100). Override via env GCAFLOW_EPOCHS.
    ACCUM      = 4     # batch=4 × ACCUM=4 → effective batch=16 (paper: 16)
    METHOD     = 'GCAFlow'

    for ds_name, categories, root, DatasetClass in DATASETS:
        for cat in categories:
            if already_done(results, METHOD, ds_name, cat):
                print(f'  SKIP {ds_name}/{cat}')
                continue
            print(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                tr_ds = DatasetClass(root=root, category=cat, split='train', img_size=IMG)
                te_ds = DatasetClass(root=root, category=cat, split='test',  img_size=IMG)
                tr_ld = get_dataloader(tr_ds, batch_size=GCAFLOW_BATCH, shuffle=True,  num_workers=4)
                te_ld = get_dataloader(te_ds, batch_size=GCAFLOW_BATCH, shuffle=False, num_workers=4)

                model = GCAFlow(n_blocks_per_scale=[8, 6, 4], expand=4,
                                img_size=IMG, top_k=25).to(DEVICE)
                trainable = [p for p in model.parameters() if p.requires_grad]
                total_opt_steps = max(1, (N_EPOCHS * len(tr_ld)) // ACCUM)
                opt   = optim.Adam(trainable, lr=GCAFLOW_LR, weight_decay=1e-5)
                sched = optim.lr_scheduler.CosineAnnealingLR(opt, total_opt_steps, eta_min=1e-6)

                model.train()
                for epoch in range(N_EPOCHS):
                    opt.zero_grad()
                    for batch_idx, (imgs, _, _, _) in enumerate(
                            tqdm(tr_ld, desc=f'  ep{epoch+1}/{N_EPOCHS} {cat}', leave=False)):
                        imgs = imgs.to(DEVICE)
                        nll  = model(imgs) / ACCUM
                        nll.backward()
                        if (batch_idx + 1) % ACCUM == 0 or batch_idx == len(tr_ld) - 1:
                            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                            opt.step()
                            sched.step()
                            opt.zero_grad()

                ckpt_dir = f'results/gcaflow/{ds_name.replace(" ","_")}/{cat}'
                os.makedirs(ckpt_dir, exist_ok=True)
                save_trainable(model, f'{ckpt_dir}/ckpt_final.pt')

                r = evaluate_model(model, te_ld, METHOD, ds_name, cat)
                print(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}'
                      f'  pAP={r.pap:.1f}  SegF1={r.seg_f1:.1f}  {r.throughput:.0f}img/s')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)
                free_gpu(model, opt, sched)
            except Exception:
                print(f'  ERROR {ds_name}/{cat}:')
                traceback.print_exc()
                free_gpu()


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 3: UniAS
# Paper: arXiv:2501.12295
# EfficientNet-B4, img=224, batch=64 (4+ACCUM16 here), AdamW lr=1e-4, 50 epochs
# ══════════════════════════════════════════════════════════════════════════════
def run_unias(results):
    from src.models.uni_as.model import UniAS

    IMG      = UNIAS_IMG     # default 224 (paper: 224). Override via env UNIAS_IMG.
    N_EPOCHS = UNIAS_EPOCHS  # default 5 (paper: 1,000). Override via env UNIAS_EPOCHS.
    ACCUM    = 16    # batch=4 × ACCUM=16 → effective batch=64 (paper: 64)
    METHOD   = 'UniAS'

    for ds_name, categories, root, DatasetClass in DATASETS:
        for cat in categories:
            if already_done(results, METHOD, ds_name, cat):
                print(f'  SKIP {ds_name}/{cat}')
                continue
            print(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                tr_ds = DatasetClass(root=root, category=cat, split='train', img_size=IMG)
                te_ds = DatasetClass(root=root, category=cat, split='test',  img_size=IMG)
                tr_ld = get_dataloader(tr_ds, batch_size=UNIAS_BATCH, shuffle=True,  num_workers=4)
                te_ld = get_dataloader(te_ds, batch_size=UNIAS_BATCH, shuffle=False, num_workers=4)

                # Paper: EfficientNet-B4, 4 levels, img=224, query_init=(1,196,256)
                model = UniAS(img_size=IMG, query_dim=256, n_levels=4,
                              n_heads=8, ffn_dim=1024).to(DEVICE)
                trainable = [p for p in model.parameters() if p.requires_grad]
                total_opt_steps = max(1, (N_EPOCHS * len(tr_ld)) // ACCUM)
                opt   = optim.AdamW(trainable, lr=UNIAS_LR, weight_decay=1e-4, eps=1e-8)
                sched = optim.lr_scheduler.CosineAnnealingLR(opt, total_opt_steps, eta_min=1e-6)

                model.train()
                for epoch in range(N_EPOCHS):
                    opt.zero_grad()
                    for batch_idx, (imgs, _, _, _) in enumerate(
                            tqdm(tr_ld, desc=f'  ep{epoch+1}/{N_EPOCHS} {cat}', leave=False)):
                        imgs = imgs.to(DEVICE)
                        loss = model(imgs) / ACCUM
                        loss.backward()
                        if (batch_idx + 1) % ACCUM == 0 or batch_idx == len(tr_ld) - 1:
                            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                            opt.step()
                            sched.step()
                            opt.zero_grad()

                ckpt_dir = f'results/unias/{ds_name.replace(" ","_")}/{cat}'
                os.makedirs(ckpt_dir, exist_ok=True)
                save_trainable(model, f'{ckpt_dir}/ckpt_final.pt')

                r = evaluate_model(model, te_ld, METHOD, ds_name, cat)
                print(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}'
                      f'  pAP={r.pap:.1f}  SegF1={r.seg_f1:.1f}  {r.throughput:.0f}img/s')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)
                free_gpu(model, opt, sched)
            except Exception:
                print(f'  ERROR {ds_name}/{cat}:')
                traceback.print_exc()
                free_gpu()


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 4: PA-CLIP (zero-shot)
# Paper: arXiv:2503.01292
# ViT-L-14-336 (open_clip), scales=(1,3,5), normal_ratio=0.10, temp=0.07
# ══════════════════════════════════════════════════════════════════════════════
def run_paclip(results):
    from src.models.pa_clip.model import PACLIP
    from torch.utils.data import Dataset as TorchDataset
    from PIL import Image as PILImage

    METHOD = 'PA-CLIP'

    # Build model once; reuse across all categories
    model = PACLIP(
        clip_model='ViT-L-14-336', pretrained='openai',
        scales=(1, 3, 5), normal_ratio=0.10, coreset_frac=0.10,
        alpha=0.5, temperature=0.07, device=DEVICE,
    )
    clip_preprocess = model.preprocess
    MASK_SIZE = 224   # upsample masks to 224 for metric computation

    class CLIPWrapper(TorchDataset):
        """Dataset wrapper that applies CLIP preprocessing."""
        def __init__(self, base_ds):
            self.base = base_ds
        def __len__(self): return len(self.base)
        def __getitem__(self, idx):
            s = self.base.samples[idx]
            image = clip_preprocess(PILImage.open(s['image_path']).convert('RGB'))
            mp = s.get('mask_path')
            if mp and os.path.exists(str(mp)):
                arr = np.array(
                    PILImage.open(mp).convert('L').resize(
                        (MASK_SIZE, MASK_SIZE), PILImage.NEAREST), dtype=np.uint8)
                mask = torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0)
            else:
                mask = torch.zeros(1, MASK_SIZE, MASK_SIZE)
            return (image, torch.tensor(s['label'], dtype=torch.long), mask,
                    {'category': s.get('category', ''), 'defect_type': s.get('defect_type', '')})

    for ds_name, categories, root, DatasetClass in DATASETS:
        for cat in categories:
            if already_done(results, METHOD, ds_name, cat):
                print(f'  SKIP {ds_name}/{cat}')
                continue
            print(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                te_base = DatasetClass(root=root, category=cat, split='test', img_size=MASK_SIZE)
                te_ds   = CLIPWrapper(te_base)
                te_ld   = get_dataloader(te_ds, batch_size=8, shuffle=False, num_workers=4)

                model.to(DEVICE)
                model.memory.reset() if hasattr(model.memory, 'reset') else None
                model.build_memory(te_ld, cat)

                def predict_paclip(imgs):
                    sc, sm = model.predict(imgs, cat)
                    sm_up = torch.nn.functional.interpolate(
                        sm, size=(MASK_SIZE, MASK_SIZE), mode='bilinear', align_corners=False)
                    return sc, sm_up

                lbls, iscores, mks, smaps = [], [], [], []
                t0 = time.time(); n = 0
                model.eval()
                with torch.no_grad():
                    for imgs, lbl, msk, _ in tqdm(te_ld, desc='  eval', leave=False):
                        imgs = imgs.to(DEVICE)
                        sc, sm = predict_paclip(imgs)
                        lbls.append(lbl.numpy())
                        iscores.append(sc.cpu().numpy())
                        mks.append(msk.squeeze(1).numpy())
                        smaps.append(sm.squeeze(1).cpu().numpy())
                        n += imgs.shape[0]
                tput = n / (time.time() - t0)

                r = evaluate_all(
                    METHOD, ds_name, cat,
                    np.concatenate(lbls), np.concatenate(iscores),
                    np.concatenate(mks),  np.concatenate(smaps),
                    throughput=tput, aupro_thresholds=100,
                )
                print(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}'
                      f'  pAP={r.pap:.1f}  SegF1={r.seg_f1:.1f}  {r.throughput:.0f}img/s')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)
                model.cpu()
                torch.cuda.empty_cache()
            except Exception:
                print(f'  ERROR {ds_name}/{cat}:')
                traceback.print_exc()
                model.cpu()
                torch.cuda.empty_cache()
                gc.collect()

    free_gpu(model)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    results  = load_results()
    t_start  = time.time()
    n_total  = sum(len(cats) for _, cats, _, _ in DATASETS)

    print(f'\n{"="*65}')
    print(f'  Full Evaluation — {DATE}')
    print(f'  Device : {DEVICE}  |  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}')
    print(f'  Datasets: MVTec AD (15) + VisA (12) + BTAD (3) = {n_total} categories')
    print(f'  Results : {RESULTS_PATH}')
    print(f'{"="*65}\n')

    methods = [
        ('KAIST Dual-KD',  run_kaist,
         f'{KAIST_NITER} iters  img={KAIST_RESIZE}->{KAIST_IMG}  AdamW+AMSGrad lr={KAIST_LR:g}  '
         f'batch={KAIST_BATCH}×{KAIST_ACCUM}=eff{KAIST_BATCH*KAIST_ACCUM}'),
        ('GCAFlow',         run_gcaflow,
         f'{GCAFLOW_EPOCHS} epochs  img={GCAFLOW_IMG}  Adam lr={GCAFLOW_LR:g}  '
         f'batch={GCAFLOW_BATCH}×4=eff{GCAFLOW_BATCH*4}'),
        ('UniAS',           run_unias,
         f'{UNIAS_EPOCHS} epochs  img={UNIAS_IMG}  EfficientNet-B4  AdamW lr={UNIAS_LR:g}  '
         f'batch={UNIAS_BATCH}×16=eff{UNIAS_BATCH*16}'),
        ('PA-CLIP',         run_paclip,
         'zero-shot  ViT-L-14-336  scales=(1,3,5)'),
    ]
    # Apply Colab method selection
    if SEL_METHODS is not None:
        methods = [m for m in methods if m[0] in SEL_METHODS]

    for method_name, run_fn, settings in methods:
        done = sum(
            1 for _, cats, _, _ in DATASETS for cat in cats
            if already_done(results, method_name, _, cat)
        )
        remaining = n_total - done
        print(f'\n{"─"*65}')
        print(f'  {method_name}  [{settings}]')
        print(f'  {done}/{n_total} already done, {remaining} to run')
        print(f'{"─"*65}')
        run_fn(results)
        elapsed = (time.time() - t_start) / 60
        print(f'\n  Elapsed so far: {elapsed:.1f} min')
        print_summary(results)

    elapsed_total = (time.time() - t_start) / 60
    print(f'\n\n{"="*65}')
    print(f'  FULL EVALUATION COMPLETE in {elapsed_total:.1f} min')
    print(f'  Results: {RESULTS_PATH}')
    print(f'{"="*65}\n')
    print_summary(results)
