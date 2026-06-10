"""
Retry script for C1 (KAIST+pAP proxy) and C2 (KAIST+VIB) missing categories.

Fixes the GPU cleanup bug that caused only bottle to succeed in C1:
  - free_gpu(*objs) only deletes local refs inside the function;
    outer model/opt/sched stay alive → second model init → OOM.
  Fix: explicit del + gc.collect() + empty_cache() at end of every iteration.

Run from project root:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/run_c1_c2_retry.py
"""

import sys, os, json, gc, time, traceback
sys.path.insert(0, '.')

import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm

DEVICE       = 'cuda' if torch.cuda.is_available() else 'cpu'
DATE         = '2026-05-21'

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
def _env_bool(name, default=False):
    v = _env(name, None)
    if v is None: return default
    return v.strip().lower() in ('1', 'true', 'yes', 'on')
def _env_list(name, default=None):
    v = _env(name, None)
    return [x.strip() for x in v.split(',') if x.strip()] if v else default

N_ITER       = _env_int('C1_NITER', _env_int('EVAL_NITER', 500))   # pAP fine-tune iters
# C1 (KAIST+pAP) hyperparameters — all overridable from the Colab CONFIG cell
C1_IMG       = _env_int('C1_IMG', 392)            # center-crop size  (paper KAIST: 392)
C1_RESIZE    = _env_int('C1_RESIZE', 448)         # resize before crop (paper KAIST: 448)
C1_LAMBDA    = _env_float('C1_LAMBDA_PAP', 0.1)   # weight on the pAP proxy loss term
C1_BATCH     = _env_int('C1_BATCH', 2)
C1_ACCUM     = _env_int('C1_ACCUM', 4)   # 2×4 = 8 effective batch (paper KAIST: 8)
C1_LR        = _env_float('C1_LR', 2e-3)
# C2 (KAIST+VIB) is OFF by default — project scope is "4 methods + C1 only".
# Set RUN_C2=true to re-enable the exploratory VIB contribution.
RUN_C2       = _env_bool('RUN_C2', False)
RESULTS_PATH = _env('EVAL_RESULTS_PATH', f'results/full_eval_{DATE}.json')
LOG_PATH     = _env('C1_LOG_PATH', f'results/c1_c2_retry_{DATE}.log')
_SEL_DATASETS = _env_list('EVAL_DATASETS')    # subset of {MVTec AD, VisA, BTAD}; None = all
_SEL_CATS     = _env_list('EVAL_CATEGORIES')  # explicit category whitelist; None = all
_MAX_CATS     = _env_int('EVAL_MAX_CATS', 0)  # >0 = keep first N categories per dataset

from src.data.mvtec import MVTecDataset, MVTEC_CATEGORIES
from src.data.visa  import VisADataset,  VISA_CATEGORIES
from src.data.btad  import BTADDataset,  BTAD_CATEGORIES
from src.data import get_dataloader

def _filter_cats(cats):
    cats = list(cats)
    if _SEL_CATS: cats = [c for c in cats if c in _SEL_CATS]
    if _MAX_CATS and _MAX_CATS > 0: cats = cats[:_MAX_CATS]
    return cats

DATASETS = [
    ('MVTec AD', MVTEC_CATEGORIES, 'datasets/mvtec-ad',              MVTecDataset),
    ('VisA',     VISA_CATEGORIES,  'datasets/VisA_anomaly_detection', VisADataset),
    ('BTAD',     BTAD_CATEGORIES,  'datasets/BTAD',                   BTADDataset),
]
# Apply Colab subset selection (datasets + categories)
DATASETS = [
    (name, _filter_cats(cats), root, cls)
    for (name, cats, root, cls) in DATASETS
    if (_SEL_DATASETS is None or name in _SEL_DATASETS)
]

import torchvision.transforms as T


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
    return (results.get(method, {}).get(dataset, {}).get(category) is not None)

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

def log(msg):
    print(msg)
    with open(LOG_PATH, 'a') as f:
        f.write(msg + '\n')

from src.metrics.evaluation import evaluate_all
import time as _time

def evaluate_model(model, test_loader, method_name, dataset_name, category):
    model.eval()
    lbls, iscores, mks, smaps = [], [], [], []
    t0 = _time.time(); n = 0
    with torch.no_grad():
        for imgs, lbl, msk, _ in test_loader:
            imgs = imgs.to(DEVICE)
            sc, sm = model.predict(imgs)
            lbls.append(lbl.numpy()); iscores.append(sc.cpu().numpy())
            mks.append(msk.squeeze(1).numpy()); smaps.append(sm.squeeze(1).cpu().numpy())
            n += imgs.shape[0]
    tput = n / (_time.time() - t0)
    return evaluate_all(method_name, dataset_name, category,
                        np.concatenate(lbls), np.concatenate(iscores),
                        np.concatenate(mks),  np.concatenate(smaps),
                        throughput=tput, aupro_thresholds=100)

def cleanup(*named_vars):
    """Proper GPU cleanup: explicitly delete named objects from caller's locals."""
    for obj in named_vars:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    torch.cuda.empty_cache()

def save_trainable(model, path):
    """Save ONLY trainable params (drops frozen teacher) → ~100× smaller than a full
    state_dict. Reload with model.load_state_dict(sd, strict=False)."""
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = {k: v for k, v in model.state_dict().items() if k in trainable}
    torch.save(sd, path)


# ══════════════════════════════════════════════════════════════════════════════
# C1: KAIST + pAP Proxy Loss
# ══════════════════════════════════════════════════════════════════════════════
def run_kaist_c1(results):
    from src.models.kaist_dual_kd.model import KAISTDualKD
    from src.losses.pap_proxy import DifferentiablePAPLoss
    from src.data.augmentation import DTDAugmentor

    IMG        = C1_IMG
    RESIZE     = C1_RESIZE  # resize before crop (paper KAIST: 448 → 392)
    LAMBDA_PAP = C1_LAMBDA
    ACCUM      = C1_ACCUM   # batch=2 × ACCUM=4 → effective batch=8 (paper KAIST: 8)
    METHOD     = 'KAIST+pAP (C1)'

    # Paper KAIST pipeline: resize 448×448 → center-crop 392×392.
    transform = T.Compose([
        T.Resize((RESIZE, RESIZE), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(IMG), T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    pap_loss_fn = DifferentiablePAPLoss(sigma_temp=0.1)
    augmentor   = DTDAugmentor(dtd_root='datasets/dtd', img_size=IMG)

    for ds_name, categories, root, DatasetClass in DATASETS:
        for cat in categories:
            if already_done(results, METHOD, ds_name, cat):
                log(f'  SKIP {ds_name}/{cat} (done)')
                continue

            # ── explicit cleanup before each new allocation ──────────────────
            model = opt = sched = None
            gc.collect(); torch.cuda.empty_cache()

            log(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                tr_ds = DatasetClass(root=root, category=cat, split='train',
                                     img_size=IMG, mask_size=IMG, transform=transform)
                te_ds = DatasetClass(root=root, category=cat, split='test',
                                     img_size=IMG, mask_size=IMG, transform=transform)
                tr_ld = get_dataloader(tr_ds, batch_size=C1_BATCH, shuffle=True,  num_workers=2)
                te_ld = get_dataloader(te_ds, batch_size=C1_BATCH, shuffle=False, num_workers=2)

                model = KAISTDualKD(img_size=IMG, drop_rate=0.2).to(DEVICE)
                trainable = list(model.get_student_params())
                opt   = optim.AdamW(trainable, lr=C1_LR, weight_decay=1e-4)
                sched = optim.lr_scheduler.CosineAnnealingLR(opt, N_ITER, eta_min=1e-6)
                train_iter = iter(tr_ld)

                model.train()
                for step in tqdm(range(N_ITER), desc=f'C1 {cat}', leave=False):
                    opt.zero_grad()
                    for _ in range(ACCUM):  # gradient accumulation → effective batch (paper: 8)
                        try:
                            images, _, _, _ = next(train_iter)
                        except StopIteration:
                            train_iter = iter(tr_ld)
                            images, _, _, _ = next(train_iter)
                        images = images.to(DEVICE)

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
                        (total / ACCUM).backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step(); sched.step()

                os.makedirs(f'results/kaist_c1/{ds_name.replace(" ","_")}/{cat}', exist_ok=True)
                save_trainable(model,
                           f'results/kaist_c1/{ds_name.replace(" ","_")}/{cat}/ckpt_final.pt')

                r = evaluate_model(model, te_ld, METHOD, ds_name, cat)
                log(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}  pAP={r.pap:.1f}')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)

            except Exception as e:
                log(f'  ERROR {ds_name}/{cat}: {e}')
                log(traceback.format_exc())
            finally:
                # ── always delete model refs in the outer scope ──────────────
                del model, opt, sched
                gc.collect(); torch.cuda.empty_cache()


# ══════════════════════════════════════════════════════════════════════════════
# C2: KAIST + VIB Regularisation  (only missing categories)
# ══════════════════════════════════════════════════════════════════════════════
def run_kaist_c2_missing(results):
    from src.models.kaist_dual_kd.model import KAISTDualKD
    from src.losses.vib import VIBRegularizer
    from src.data.augmentation import DTDAugmentor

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
                log(f'  SKIP {ds_name}/{cat} (done)')
                continue

            # ── explicit cleanup before each new allocation ──────────────────
            model = vib = opt = sched = None
            gc.collect(); torch.cuda.empty_cache()

            log(f'\n  [{METHOD}] {ds_name}/{cat}')
            try:
                tr_ds = DatasetClass(root=root, category=cat, split='train',
                                     img_size=IMG, mask_size=IMG, transform=transform)
                te_ds = DatasetClass(root=root, category=cat, split='test',
                                     img_size=IMG, mask_size=IMG, transform=transform)
                tr_ld = get_dataloader(tr_ds, batch_size=2, shuffle=True,  num_workers=2)
                te_ld = get_dataloader(te_ds, batch_size=2, shuffle=False, num_workers=2)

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

                    s_patches = model.decoder_student(images)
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
                save_trainable(model,
                           f'results/kaist_c2/{ds_name.replace(" ","_")}/{cat}/ckpt_final.pt')

                r = evaluate_model(model, te_ld, METHOD, ds_name, cat)
                log(f'    AUROC={r.image_auroc:.1f}  AU-PRO={r.au_pro:.1f}  pAP={r.pap:.1f}')
                record(results, METHOD, ds_name, cat, r)
                save_results(results)

            except Exception as e:
                log(f'  ERROR {ds_name}/{cat}: {e}')
                log(traceback.format_exc())
            finally:
                del model, vib, opt, sched
                gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    results = load_results()
    t_start = time.time()

    log(f'\nDevice: {DEVICE}  |  N_ITER={N_ITER}  |  Results: {RESULTS_PATH}')

    n_cats = sum(len(cats) for _, cats, _, _ in DATASETS)
    c1_done = sum(1 for _, cats, _, _ in DATASETS
                  for cat in cats if already_done(results, 'KAIST+pAP (C1)', _, cat))
    log(f'C1 already done: {c1_done}/{n_cats}  |  RUN_C2={RUN_C2}')
    log(f'C1 config: img={C1_RESIZE}->{C1_IMG}  iters={N_ITER}  batch={C1_BATCH}×accum{C1_ACCUM}'
        f'=eff{C1_BATCH*C1_ACCUM}  lr={C1_LR}  lambda_pAP={C1_LAMBDA}')

    log('\n' + '='*60)
    log('  KAIST+pAP (C1) — retry missing categories')
    log('='*60)
    run_kaist_c1(results)

    elapsed = (time.time() - t_start) / 60
    log(f'\n  C1 done. Elapsed: {elapsed:.1f} min')

    # C2 (VIB) is out of scope by default. Enable with RUN_C2=true.
    if RUN_C2:
        log('\n' + '='*60)
        log('  KAIST+VIB (C2) — retry missing categories')
        log('='*60)
        run_kaist_c2_missing(results)
    else:
        log('\n  KAIST+VIB (C2) skipped (RUN_C2 not set — project scope is C1 only).')

    elapsed = (time.time() - t_start) / 60
    log(f'\nRETRY COMPLETE in {elapsed:.1f} min')
    log(f'Results saved to: {RESULTS_PATH}')

    # Print summary
    summary_methods = ['KAIST+pAP (C1)'] + (['KAIST+VIB (C2)'] if RUN_C2 else [])
    for method in summary_methods:
        ds_dict = results.get(method, {})
        for ds, cats in ds_dict.items():
            vals = list(cats.values())
            if not vals: continue
            m_auroc = np.mean([v['image_auroc'] for v in vals])
            m_pro   = np.mean([v['au_pro']       for v in vals])
            m_pap   = np.mean([v['pap']           for v in vals])
            log(f'  [{method}] {ds}: {len(vals)} cats | '
                f'AUROC={m_auroc:.1f}  AU-PRO={m_pro:.1f}  pAP={m_pap:.1f}')
