"""
Full evaluation script — all 4 methods across MVTec AD, VisA, BTAD.

Run from project root:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_full_eval.py

Results are saved incrementally to results/full_eval_<date>.json so the run
is resumable: already-completed (method, dataset, category) triples are skipped.

Training settings (demo-quality, fast):
  KAIST Dual-KD : N_ITER=500, img_size=256 (256px safe for 7.62GB GPU)
  GCAFlow        : N_ITER=500, img_size=256
  UniAS          : N_ITER=500, img_size=256
  PA-CLIP        : zero-shot  (no training), img_size=224
"""

import sys, os, json, gc, time
sys.path.insert(0, '.')

import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm

DEVICE    = 'cuda' if torch.cuda.is_available() else 'cpu'
DATE      = '2026-05-21'
N_ITER    = 500
RESULTS_PATH = f'results/full_eval_{DATE}.json'

# ── Dataset catalogs ──────────────────────────────────────────────────────────
from src.data.mvtec import MVTecDataset, MVTEC_CATEGORIES
from src.data.visa  import VisADataset,  VISA_CATEGORIES
from src.data.btad  import BTADDataset,  BTAD_CATEGORIES
from src.data import get_dataloader

DATASETS = [
    ('MVTec AD', MVTEC_CATEGORIES, 'datasets/mvtec-ad',                   MVTecDataset),
    ('VisA',     VISA_CATEGORIES,  'datasets/VisA_anomaly_detection',      VisADataset),
    ('BTAD',     BTAD_CATEGORIES,  'datasets/BTAD',                        BTADDataset),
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
    return (results.get(method, {})
                   .get(dataset, {})
                   .get(category) is not None)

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
        for imgs, lbl, msk, _ in test_loader:
            imgs = imgs.to(DEVICE)
            sc, sm = model.predict(imgs)
            lbls.append(lbl.numpy()); iscores.append(sc.cpu().numpy())
            mks.append(msk.squeeze(1).numpy()); smaps.append(sm.squeeze(1).cpu().numpy())
            n += imgs.shape[0]
    tput = n / (time.time() - t0)
    return evaluate_all(method_name, dataset_name, category,
                        np.concatenate(lbls), np.concatenate(iscores),
                        np.concatenate(mks),  np.concatenate(smaps),
                        throughput=tput, aupro_thresholds=100)

def free_gpu(*objs):
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()

def print_summary(results):
    for method, ds_dict in results.items():
        for ds, cat_dict in ds_dict.items():
            vals = list(cat_dict.values())
            if not vals: continue
            m_auroc = np.mean([v['image_auroc'] for v in vals])
            m_pap   = np.mean([v['pap']         for v in vals])
            m_pro   = np.mean([v['au_pro']       for v in vals])
            print(f'  [{method}] {ds}: {len(vals)} cats | '
                  f'AUROC={m_auroc:.1f}  AU-PRO={m_pro:.1f}  pAP={m_pap:.1f}')

# ══════════════════════════════════════════════════════════════════════════════
# METHOD 1: KAIST Dual-KD
# ══════════════════════════════════════════════════════════════════════════════
def run_kaist(results):
    from src.models.kaist_dual_kd.model import KAISTDualKD
    import torchvision.transforms as T

    IMG = 256
    transform = T.Compose([
        T.Resize(IMG, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(IMG),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    METHOD = 'KAIST Dual-KD'

    for ds_name, categories, root, DatasetClass in DATASETS:
        for cat in categories:
            if already_done(results, METHOD, ds_name, cat):
                print(f'  SKIP {ds_name}/{cat} (done)')
                continue
            print(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                tr_ds = DatasetClass(root=root, category=cat, split='train',
                                     img_size=IMG, mask_size=IMG, transform=transform)
                te_ds = DatasetClass(root=root, category=cat, split='test',
                                     img_size=IMG, mask_size=IMG, transform=transform)
                tr_ld = get_dataloader(tr_ds, batch_size=4, shuffle=True,  num_workers=4)
                te_ld = get_dataloader(te_ds, batch_size=4, shuffle=False, num_workers=4)

                model = KAISTDualKD(img_size=IMG, drop_rate=0.2).to(DEVICE)
                trainable = [p for p in model.parameters() if p.requires_grad]
                opt   = optim.AdamW(trainable, lr=2e-3, weight_decay=1e-4)
                sched = optim.lr_scheduler.CosineAnnealingLR(opt, N_ITER, eta_min=1e-6)
                train_iter = iter(tr_ld)

                model.train()
                for step in tqdm(range(N_ITER), desc=f'Train {cat}', leave=False):
                    try:
                        imgs, _, _, _ = next(train_iter)
                    except StopIteration:
                        train_iter = iter(tr_ld)
                        imgs, _, _, _ = next(train_iter)
                    imgs = imgs.to(DEVICE)
                    opt.zero_grad()
                    out = model(imgs)
                    out['loss'].backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step(); sched.step()

                os.makedirs(f'results/kaist_dual_kd/{ds_name.replace(" ","_")}/{cat}', exist_ok=True)
                torch.save(model.state_dict(),
                           f'results/kaist_dual_kd/{ds_name.replace(" ","_")}/{cat}/ckpt_final.pt')

                r = evaluate_model(model, te_ld, METHOD, ds_name, cat)
                print(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}  pAP={r.pap:.1f}')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)
                free_gpu(model, opt, sched)
            except Exception as e:
                print(f'  ERROR {ds_name}/{cat}: {e}')
                free_gpu()


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 2: GCAFlow
# ══════════════════════════════════════════════════════════════════════════════
def run_gcaflow(results):
    from src.models.gca_flow.model import GCAFlow

    IMG = 256
    METHOD = 'GCAFlow'

    for ds_name, categories, root, DatasetClass in DATASETS:
        for cat in categories:
            if already_done(results, METHOD, ds_name, cat):
                print(f'  SKIP {ds_name}/{cat} (done)')
                continue
            print(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                tr_ds = DatasetClass(root=root, category=cat, split='train', img_size=IMG)
                te_ds = DatasetClass(root=root, category=cat, split='test',  img_size=IMG)
                tr_ld = get_dataloader(tr_ds, batch_size=8, shuffle=True,  num_workers=4)
                te_ld = get_dataloader(te_ds, batch_size=8, shuffle=False, num_workers=4)

                model = GCAFlow(n_blocks_per_scale=[8,6,4], expand=4,
                                img_size=IMG, top_k=25).to(DEVICE)
                trainable = [p for p in model.parameters() if p.requires_grad]
                opt   = optim.Adam(trainable, lr=2e-4, weight_decay=1e-5)
                sched = optim.lr_scheduler.CosineAnnealingLR(opt, N_ITER, eta_min=1e-6)
                train_iter = iter(tr_ld)

                model.train()
                for step in tqdm(range(N_ITER), desc=f'Train {cat}', leave=False):
                    try:
                        imgs, _, _, _ = next(train_iter)
                    except StopIteration:
                        train_iter = iter(tr_ld)
                        imgs, _, _, _ = next(train_iter)
                    imgs = imgs.to(DEVICE)
                    opt.zero_grad()
                    nll = model(imgs)
                    nll.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step(); sched.step()

                os.makedirs(f'results/gca_flow/{ds_name.replace(" ","_")}/{cat}', exist_ok=True)
                torch.save(model.state_dict(),
                           f'results/gca_flow/{ds_name.replace(" ","_")}/{cat}/ckpt_final.pt')

                r = evaluate_model(model, te_ld, METHOD, ds_name, cat)
                print(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}  pAP={r.pap:.1f}')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)
                free_gpu(model, opt, sched)
            except Exception as e:
                print(f'  ERROR {ds_name}/{cat}: {e}')
                free_gpu()


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 3: UniAS
# ══════════════════════════════════════════════════════════════════════════════
def run_unias(results):
    from src.models.uni_as.model import UniAS

    IMG = 256
    METHOD = 'UniAS'

    for ds_name, categories, root, DatasetClass in DATASETS:
        for cat in categories:
            if already_done(results, METHOD, ds_name, cat):
                print(f'  SKIP {ds_name}/{cat} (done)')
                continue
            print(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                tr_ds = DatasetClass(root=root, category=cat, split='train', img_size=IMG)
                te_ds = DatasetClass(root=root, category=cat, split='test',  img_size=IMG)
                tr_ld = get_dataloader(tr_ds, batch_size=4, shuffle=True,  num_workers=4)
                te_ld = get_dataloader(te_ds, batch_size=4, shuffle=False, num_workers=4)

                model = UniAS(img_size=IMG, query_dim=256, n_levels=3,
                              n_heads=8, ffn_dim=1024).to(DEVICE)
                trainable = [p for p in model.parameters() if p.requires_grad]
                opt   = optim.AdamW(trainable, lr=1e-4, weight_decay=1e-4, eps=1e-8)
                sched = optim.lr_scheduler.CosineAnnealingLR(opt, N_ITER, eta_min=1e-6)
                train_iter = iter(tr_ld)

                model.train()
                for step in tqdm(range(N_ITER), desc=f'Train {cat}', leave=False):
                    try:
                        imgs, _, _, _ = next(train_iter)
                    except StopIteration:
                        train_iter = iter(tr_ld)
                        imgs, _, _, _ = next(train_iter)
                    imgs = imgs.to(DEVICE)
                    opt.zero_grad()
                    loss = model(imgs)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step(); sched.step()

                os.makedirs(f'results/uni_as/{ds_name.replace(" ","_")}/{cat}', exist_ok=True)
                torch.save(model.state_dict(),
                           f'results/uni_as/{ds_name.replace(" ","_")}/{cat}/ckpt_final.pt')

                r = evaluate_model(model, te_ld, METHOD, ds_name, cat)
                print(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}  pAP={r.pap:.1f}')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)
                free_gpu(model, opt, sched)
            except Exception as e:
                print(f'  ERROR {ds_name}/{cat}: {e}')
                free_gpu()


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 4: PA-CLIP (zero-shot)
# ══════════════════════════════════════════════════════════════════════════════
def run_paclip(results):
    from src.models.pa_clip.model import PACLIP
    from torch.utils.data import Dataset as TorchDataset
    from PIL import Image as PILImage

    IMG    = 224
    METHOD = 'PA-CLIP'

    # Load model once and reuse (CPU when not needed)
    model = PACLIP(clip_model='ViT-L-14', pretrained='openai',
                   scales=(1,3,5), normal_ratio=0.10, coreset_frac=0.10,
                   alpha=0.5, device=DEVICE)
    clip_preprocess = model.preprocess

    class CLIPDatasetWrapper(TorchDataset):
        """Wraps any dataset with CLIP preprocessing."""
        def __init__(self, base_ds):
            self.base = base_ds
            self.mask_size = IMG
        def __len__(self): return len(self.base)
        def __getitem__(self, idx):
            img_path = self.base.samples[idx]['image_path']
            label    = self.base.samples[idx]['label']
            mask_path= self.base.samples[idx]['mask_path']
            cat      = self.base.samples[idx]['category']
            defect   = self.base.samples[idx]['defect_type']
            image = clip_preprocess(PILImage.open(img_path).convert('RGB'))
            if mask_path is not None and os.path.exists(str(mask_path)):
                msk = PILImage.open(mask_path).convert('L').resize(
                    (self.mask_size, self.mask_size), PILImage.NEAREST)
                arr = np.array(msk, np.uint8)
                # Handle both {0,1} (VisA) and {0,255} (MVTec/BTAD) mask encodings
                mask = torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0)
            else:
                mask = torch.zeros(1, self.mask_size, self.mask_size)
            return image, torch.tensor(label, dtype=torch.long), mask, \
                   {'category': cat, 'defect_type': defect}

    for ds_name, categories, root, DatasetClass in DATASETS:
        for cat in categories:
            if already_done(results, METHOD, ds_name, cat):
                print(f'  SKIP {ds_name}/{cat} (done)')
                continue
            print(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                te_base = DatasetClass(root=root, category=cat, split='test', img_size=IMG)
                te_ds   = CLIPDatasetWrapper(te_base)
                te_ld   = get_dataloader(te_ds, batch_size=8, shuffle=False, num_workers=4)

                model.to(DEVICE)
                model.build_memory(te_ld, cat)

                lbls, iscores, mks, smaps = [], [], [], []
                t0 = time.time(); n = 0
                model.eval()
                with torch.no_grad():
                    for imgs, lbl, msk, _ in te_ld:
                        imgs = imgs.to(DEVICE)
                        sc, sm = model.predict(imgs, cat)
                        lbls.append(lbl.numpy()); iscores.append(sc.cpu().numpy())
                        mks.append(msk.squeeze(1).numpy())
                        smaps.append(sm.squeeze(1).cpu().numpy())
                        n += imgs.shape[0]
                tput = n / (time.time() - t0)

                r = evaluate_all(METHOD, ds_name, cat,
                                 np.concatenate(lbls), np.concatenate(iscores),
                                 np.concatenate(mks),  np.concatenate(smaps),
                                 throughput=tput, aupro_thresholds=100)
                print(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}  pAP={r.pap:.1f}')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)
                model.cpu(); torch.cuda.empty_cache()
            except Exception as e:
                print(f'  ERROR {ds_name}/{cat}: {e}')
                model.cpu(); torch.cuda.empty_cache(); gc.collect()

    free_gpu(model)


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 5: KAIST + pAP Proxy Loss (Contribution 1)
# ══════════════════════════════════════════════════════════════════════════════
def run_kaist_c1(results):
    from src.models.kaist_dual_kd.model import KAISTDualKD
    from src.losses.pap_proxy import DifferentiablePAPLoss
    from src.data.augmentation import DTDAugmentor
    import torchvision.transforms as T

    IMG        = 256
    LAMBDA_PAP = 0.1
    METHOD     = 'KAIST+pAP (C1)'

    transform = T.Compose([
        T.Resize(IMG, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(IMG), T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    pap_loss_fn = DifferentiablePAPLoss(sigma_temp=0.1)
    augmentor   = DTDAugmentor(dtd_root='datasets/dtd', img_size=IMG)

    for ds_name, categories, root, DatasetClass in DATASETS:
        for cat in categories:
            if already_done(results, METHOD, ds_name, cat):
                print(f'  SKIP {ds_name}/{cat} (done)')
                continue
            print(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                tr_ds = DatasetClass(root=root, category=cat, split='train',
                                     img_size=IMG, mask_size=IMG, transform=transform)
                te_ds = DatasetClass(root=root, category=cat, split='test',
                                     img_size=IMG, mask_size=IMG, transform=transform)
                tr_ld = get_dataloader(tr_ds, batch_size=2, shuffle=True,  num_workers=4)
                te_ld = get_dataloader(te_ds, batch_size=2, shuffle=False, num_workers=4)

                model = KAISTDualKD(img_size=IMG, drop_rate=0.2).to(DEVICE)
                trainable = list(model.get_student_params())
                opt   = optim.AdamW(trainable, lr=2e-3, weight_decay=1e-4)
                sched = optim.lr_scheduler.CosineAnnealingLR(opt, N_ITER, eta_min=1e-6)
                train_iter = iter(tr_ld)

                model.train()
                for step in tqdm(range(N_ITER), desc=f'C1 {cat}', leave=False):
                    try:
                        images, _, _, _ = next(train_iter)
                    except StopIteration:
                        train_iter = iter(tr_ld)
                        images, _, _, _ = next(train_iter)
                    images = images.to(DEVICE)
                    opt.zero_grad()

                    out = model(images)
                    l_distill = out['loss']

                    aug_imgs, pseudo_masks = [], []
                    for img in images:
                        ai, am = augmentor.augment(img.cpu())
                        aug_imgs.append(ai); pseudo_masks.append(am)
                    aug_batch  = torch.stack(aug_imgs).to(DEVICE)
                    mask_batch = torch.stack(pseudo_masks).unsqueeze(1).to(DEVICE)

                    model.eval()
                    with torch.enable_grad():
                        _, score_map = model.predict(aug_batch)
                    model.train()

                    l_pap = pap_loss_fn(score_map, mask_batch)
                    total = l_distill + LAMBDA_PAP * l_pap
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step(); sched.step()

                os.makedirs(f'results/kaist_c1/{ds_name.replace(" ","_")}/{cat}', exist_ok=True)
                torch.save(model.state_dict(),
                           f'results/kaist_c1/{ds_name.replace(" ","_")}/{cat}/ckpt_final.pt')

                r = evaluate_model(model, te_ld, METHOD, ds_name, cat)
                print(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}  pAP={r.pap:.1f}')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)
                free_gpu(model, opt, sched)
            except Exception as e:
                print(f'  ERROR {ds_name}/{cat}: {e}')
                free_gpu()


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 6: KAIST + VIB Regularisation (Contribution 2)
# ══════════════════════════════════════════════════════════════════════════════
def run_kaist_c2(results):
    from src.models.kaist_dual_kd.model import KAISTDualKD
    from src.losses.vib import VIBRegularizer
    from src.data.augmentation import DTDAugmentor
    import torchvision.transforms as T

    IMG        = 256
    LAMBDA_VIB = 0.01
    BETA       = 0.5
    METHOD     = 'KAIST+VIB (C2)'

    transform = T.Compose([
        T.Resize(IMG, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(IMG), T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    augmentor = DTDAugmentor(dtd_root='datasets/dtd', img_size=IMG)

    for ds_name, categories, root, DatasetClass in DATASETS:
        for cat in categories:
            if already_done(results, METHOD, ds_name, cat):
                print(f'  SKIP {ds_name}/{cat} (done)')
                continue
            print(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                tr_ds = DatasetClass(root=root, category=cat, split='train',
                                     img_size=IMG, mask_size=IMG, transform=transform)
                te_ds = DatasetClass(root=root, category=cat, split='test',
                                     img_size=IMG, mask_size=IMG, transform=transform)
                tr_ld = get_dataloader(tr_ds, batch_size=2, shuffle=True,  num_workers=4)
                te_ld = get_dataloader(te_ds, batch_size=2, shuffle=False, num_workers=4)

                model = KAISTDualKD(img_size=IMG, drop_rate=0.2).to(DEVICE)
                vib   = VIBRegularizer(in_dim=768, z_dim=256, beta=BETA).to(DEVICE)
                all_params = list(model.get_student_params()) + list(vib.parameters())
                opt   = optim.AdamW(all_params, lr=2e-3, weight_decay=1e-4)
                sched = optim.lr_scheduler.CosineAnnealingLR(opt, N_ITER, eta_min=1e-6)
                train_iter = iter(tr_ld)

                model.train(); vib.train()
                for step in tqdm(range(N_ITER), desc=f'C2 {cat}', leave=False):
                    try:
                        images, _, _, _ = next(train_iter)
                    except StopIteration:
                        train_iter = iter(tr_ld)
                        images, _, _, _ = next(train_iter)
                    images = images.to(DEVICE)

                    aug_imgs, _ = zip(*[augmentor.augment(img.cpu()) for img in images])
                    aug_batch = torch.stack(list(aug_imgs)).to(DEVICE)

                    opt.zero_grad()
                    out = model(images)
                    l_distill = out['loss']

                    t_patches, _ = model._teacher_forward(images)
                    s_patches    = model.decoder_student(images)
                    feat_n = s_patches[-1].mean(dim=1)

                    with torch.no_grad():
                        s_patches_a = model.decoder_student(aug_batch)
                    feat_a = s_patches_a[-1].mean(dim=1)

                    _, l_vib = vib(feat_n, feat_a)
                    total = l_distill + LAMBDA_VIB * l_vib
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    opt.step(); sched.step()

                os.makedirs(f'results/kaist_c2/{ds_name.replace(" ","_")}/{cat}', exist_ok=True)
                torch.save({'model': model.state_dict(), 'vib': vib.state_dict()},
                           f'results/kaist_c2/{ds_name.replace(" ","_")}/{cat}/ckpt_final.pt')

                r = evaluate_model(model, te_ld, METHOD, ds_name, cat)
                print(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}  pAP={r.pap:.1f}')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)
                free_gpu(model, vib, opt, sched)
            except Exception as e:
                print(f'  ERROR {ds_name}/{cat}: {e}')
                free_gpu()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    results = load_results()
    t_start = time.time()

    print(f'\nDevice: {DEVICE}  |  N_ITER={N_ITER}  |  Results: {RESULTS_PATH}')
    total_cats = sum(len(c) for _, c, _, _ in DATASETS)
    print(f'Datasets: MVTec AD (15) + VisA (12) + BTAD (3) = {total_cats} categories × 6 methods\n')

    methods = [
        ('KAIST Dual-KD',   run_kaist),
        ('GCAFlow',          run_gcaflow),
        ('UniAS',            run_unias),
        ('PA-CLIP',          run_paclip),
        ('KAIST+pAP (C1)',   run_kaist_c1),
        ('KAIST+VIB (C2)',   run_kaist_c2),
    ]

    for method_name, run_fn in methods:
        done_count = sum(
            1 for _, cats, _, _ in DATASETS
            for cat in cats
            if already_done(results, method_name, _, cat)
            for _, cats2, _, _ in DATASETS  # dummy
        )
        print(f'\n{"="*60}')
        print(f'  {method_name}')
        print(f'{"="*60}')
        run_fn(results)
        elapsed = (time.time() - t_start) / 60
        print(f'\n  Done. Total elapsed: {elapsed:.1f} min')
        print_summary(results)

    elapsed_total = (time.time() - t_start) / 60
    print(f'\n\nFULL EVALUATION COMPLETE in {elapsed_total:.1f} min')
    print(f'Results saved to: {RESULTS_PATH}')
    print_summary(results)
