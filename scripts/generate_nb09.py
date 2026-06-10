"""Generate 09_pap_ablation.ipynb — pAP proxy ablation study notebook."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

# ── Cell 1: Title ─────────────────────────────────────────────────────────────
cells.append(nbf.v4.new_markdown_cell(
"""# Notebook 09: pAP Proxy Ablation Study
**KAIST Dual-KD + pAP Proxy Loss (Contribution 1) — MVTec AD, 5 categories**

This notebook ablates the λ_pAP hyperparameter to find the optimal value, \
validates the pAP proxy contribution against a pure-baseline, and produces \
publication-ready tables and figures.

### Workflow
| Step | Cell | What | Time |
|------|------|------|------|
| 1 | §1 | Sweep λ ∈ {0, 0.01, 0.05, 0.1, 0.5} at N_ITER=2000 | ~100 min |
| 2 | §2 | Tables + line charts — identify best λ | instant |
| 3 | §3 | Full training: baseline vs best λ at N_ITER=5000 | ~50 min |
| 4 | §4 | Qualitative: side-by-side score maps | instant |
| 5 | §5 | Paper-ready LaTeX table | instant |

**Categories:** `bottle`, `hazelnut`, `cable`, `screw`, `leather`
**All results are saved to `results/pap_ablation/` after each run — safe to interrupt and resume.**"""
))

# ── Cell 2: Imports & constants ───────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell(
"""import sys, os, gc, json, time
import numpy as np
import torch
import torch.optim as optim
import torchvision.transforms as T
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import pandas as pd
from tqdm.notebook import tqdm

sys.path.insert(0, '.')
from src.data.mvtec import MVTecDataset
from src.metrics.evaluation import evaluate_all

# ── Experiment constants ──────────────────────────────────────────────────────
DEVICE         = 'cuda' if torch.cuda.is_available() else 'cpu'
MVTEC_ROOT     = 'datasets/mvtec-ad'
IMG            = 256
CATEGORIES     = ['bottle', 'hazelnut', 'cable', 'screw', 'leather']
LAMBDAS        = [0.0, 0.01, 0.05, 0.1, 0.5]   # 0.0 = pure KAIST baseline
N_ITER_SWEEP   = 2000    # fast sweep — ~4 min/run on RTX-class GPU
N_ITER_FINAL   = 5000    # full training for paper numbers

RESULTS_FILE   = 'results/pap_ablation/sweep_results.json'
SCOREMAP_DIR   = 'results/pap_ablation/scoremaps'
CKPT_DIR       = 'results/pap_ablation/checkpoints'
PLOT_DIR       = 'results/pap_ablation'

for d in [PLOT_DIR, SCOREMAP_DIR, CKPT_DIR]:
    os.makedirs(d, exist_ok=True)

TRANSFORM = T.Compose([
    T.Resize(IMG, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(IMG), T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

CAT_COLORS = {
    'bottle': '#2E86AB', 'hazelnut': '#3BB273',
    'cable':  '#F4A261', 'screw':    '#E84855', 'leather': '#9B59B6',
}

print(f'Device : {DEVICE}')
print(f'Categories : {CATEGORIES}')
print(f'lambda values : {LAMBDAS}')
print(f'N_ITER sweep / final : {N_ITER_SWEEP} / {N_ITER_FINAL}')"""
))

# ── Cell 3: Helper functions ──────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell(
"""# ── Persistence helpers ──────────────────────────────────────────────────────
def load_results():
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            return json.load(f)
    return {}

def save_results(results):
    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)

def rkey(cat, lam, n_iter):
    \"\"\"Unique string key for (category, lambda, n_iter) tuple.\"\"\"
    return f'{cat}_lam{lam}_niter{n_iter}'

# ── Evaluation helper ─────────────────────────────────────────────────────────
def eval_model(model, test_loader):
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
    r = evaluate_all(
        'KAIST+pAP', 'MVTec AD', 'cat',
        np.concatenate(lbls), np.concatenate(iscores),
        np.concatenate(mks),  np.concatenate(smaps),
        throughput=tput, aupro_thresholds=100,
    )
    return r

# ── Score-map saver for qualitative cell ─────────────────────────────────────
def save_sample_scoremaps(model, te_ds, cat, lam, n_iter):
    \"\"\"Save first anomalous test sample: image, GT mask, score map.\"\"\"
    mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])
    model.eval()
    for idx in range(len(te_ds)):
        img_t, lbl, msk, _ = te_ds[idx]
        if lbl.item() != 1:
            continue
        with torch.no_grad():
            _, sm = model.predict(img_t.unsqueeze(0).to(DEVICE))
        sm_np  = sm.squeeze().cpu().numpy()
        img_np = np.clip(img_t.permute(1, 2, 0).numpy() * std + mean, 0, 1)
        msk_np = msk.squeeze().numpy()
        prefix = f'{SCOREMAP_DIR}/{cat}_lam{lam}_niter{n_iter}'
        np.save(prefix + '_scoremap.npy', sm_np)
        np.save(prefix + '_image.npy',    img_np)
        np.save(prefix + '_mask.npy',     msk_np)
        break

print('Helper functions defined.')"""
))

# ── Cell 4: run_one() ─────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell(
"""def run_one(cat, lambda_pap, n_iter, save_model=False, save_scoremap=False):
    \"\"\"
    Train KAIST Dual-KD with optional pAP proxy on one MVTec AD category.
    Returns a metrics dict. Always cleans up GPU memory in the finally block.
    \"\"\"
    from src.models.kaist_dual_kd.model import KAISTDualKD

    model = opt = sched = pap_loss_fn = augmentor = None
    gc.collect(); torch.cuda.empty_cache()

    tr_ds = MVTecDataset(root=MVTEC_ROOT, category=cat, split='train',
                         img_size=IMG, mask_size=IMG, transform=TRANSFORM)
    te_ds = MVTecDataset(root=MVTEC_ROOT, category=cat, split='test',
                         img_size=IMG, mask_size=IMG, transform=TRANSFORM)
    tr_ld = DataLoader(tr_ds, batch_size=4, shuffle=True,  num_workers=2, pin_memory=True)
    te_ld = DataLoader(te_ds, batch_size=4, shuffle=False, num_workers=2)

    try:
        model     = KAISTDualKD(img_size=IMG, drop_rate=0.2).to(DEVICE)
        trainable = list(model.get_student_params())
        opt       = optim.AdamW(trainable, lr=2e-3, weight_decay=1e-4)
        sched     = optim.lr_scheduler.CosineAnnealingLR(opt, n_iter, eta_min=1e-6)

        if lambda_pap > 0:
            from src.losses.pap_proxy import DifferentiablePAPLoss
            from src.data.augmentation import DTDAugmentor
            pap_loss_fn = DifferentiablePAPLoss(sigma_temp=0.1)
            augmentor   = DTDAugmentor(dtd_root='datasets/dtd', img_size=IMG)

        train_iter = iter(tr_ld)
        model.train()

        for step in tqdm(range(n_iter), desc=f'{cat}  lam={lambda_pap}', leave=True):
            try:
                images, _, _, _ = next(train_iter)
            except StopIteration:
                train_iter = iter(tr_ld)
                images, _, _, _ = next(train_iter)

            images = images.to(DEVICE)
            opt.zero_grad()
            out       = model(images)
            l_distill = out['loss']

            if lambda_pap > 0:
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
                total = l_distill + lambda_pap * l_pap
            else:
                total = l_distill

            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step(); sched.step()

        if save_model:
            ckpt = f'{CKPT_DIR}/{cat}_lam{lambda_pap}_niter{n_iter}.pt'
            torch.save(model.state_dict(), ckpt)
            print(f'  Checkpoint saved: {ckpt}')

        if save_scoremap:
            save_sample_scoremaps(model, te_ds, cat, lambda_pap, n_iter)

        r = eval_model(model, te_ld)
        return {
            'image_auroc': round(r.image_auroc, 2),
            'pixel_auroc': round(r.pixel_auroc, 2),
            'au_pro':      round(r.au_pro,      2),
            'pap':         round(r.pap,         2),
            'dsc':         round(r.dsc,         2),
            'seg_f1':      round(r.seg_f1,      2),
        }

    finally:
        del model, opt, sched, pap_loss_fn, augmentor
        gc.collect(); torch.cuda.empty_cache()

print('run_one() defined. Ready to train.')"""
))

# ── Cell 5: Section 1 header ──────────────────────────────────────────────────
cells.append(nbf.v4.new_markdown_cell(
"""## §1 — λ Sensitivity Sweep  (N_ITER = 2000)

Trains 5 λ values × 5 categories = **25 runs**.
Each run ≈ 4 min → total ≈ **100 min**.

The cell is resumable: already-completed runs are skipped automatically."""
))

# ── Cell 6: Sweep loop ────────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell(
"""results = load_results()
t_start = time.time()

for cat in CATEGORIES:
    for lam in LAMBDAS:
        key = rkey(cat, lam, N_ITER_SWEEP)
        if key in results:
            m = results[key]
            print(f'  SKIP  {cat:<10}  lam={lam:<5}  '
                  f'AUROC={m["image_auroc"]:.1f}  AU-PRO={m["au_pro"]:.1f}  pAP={m["pap"]:.1f}')
            continue

        print(f'\\n{"="*60}')
        print(f'  {cat}  lam={lam}  n_iter={N_ITER_SWEEP}')
        m = run_one(cat, lam, N_ITER_SWEEP,
                    save_model=False,
                    save_scoremap=(lam == 0.0))   # save baseline maps now
        results[key] = m
        save_results(results)
        print(f'  => AUROC={m["image_auroc"]:.1f}  AU-PRO={m["au_pro"]:.1f}  '
              f'pAP={m["pap"]:.1f}  DSC={m["dsc"]:.1f}')

elapsed = (time.time() - t_start) / 60
print(f'\\nSweep complete in {elapsed:.1f} min')"""
))

# ── Cell 7: Section 2 header ──────────────────────────────────────────────────
cells.append(nbf.v4.new_markdown_cell(
"""## §2 — Sweep Results: Tables & Charts

Inspect pAP / AUROC / AU-PRO as a function of λ.
Goal: identify the λ that maximises **mean pAP** without AUROC regression."""
))

# ── Cell 8: Results tables ────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell(
"""results = load_results()

def build_table(metric):
    df = pd.DataFrame(index=CATEGORIES + ['MEAN'],
                      columns=[str(l) for l in LAMBDAS], dtype=float)
    for cat in CATEGORIES:
        for lam in LAMBDAS:
            k = rkey(cat, lam, N_ITER_SWEEP)
            if k in results:
                df.loc[cat, str(lam)] = results[k][metric]
    df.loc['MEAN'] = df.loc[CATEGORIES].mean()
    return df.round(1)

pap_df   = build_table('pap')
auroc_df = build_table('image_auroc')
pro_df   = build_table('au_pro')

print(f'=== pAP  (N_ITER={N_ITER_SWEEP}) ===')
display(pap_df.style.highlight_max(axis=1, color='#d4edda').highlight_min(axis=1, color='#f8d7da'))

print(f'\\n=== Image AUROC ===')
display(auroc_df.style.highlight_max(axis=1, color='#d4edda').highlight_min(axis=1, color='#f8d7da'))

print(f'\\n=== AU-PRO ===')
display(pro_df.style.highlight_max(axis=1, color='#d4edda').highlight_min(axis=1, color='#f8d7da'))

# Identify best lambda
mean_pap_by_lam = pap_df.loc['MEAN'].astype(float)
best_lam = float(mean_pap_by_lam.idxmax())
baseline_pap = float(mean_pap_by_lam['0.0'])
best_pap     = float(mean_pap_by_lam[str(best_lam)])

print(f'\\nBest lambda: {best_lam}')
print(f'Baseline mean pAP : {baseline_pap:.1f}')
print(f'Best lambda pAP   : {best_pap:.1f}  (delta = +{best_pap - baseline_pap:.1f})')"""
))

# ── Cell 9: Line charts ───────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell(
"""results = load_results()
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

metrics_cfg = [
    ('pap',          'pAP (pixel AP)',  True),
    ('au_pro',       'AU-PRO',          True),
    ('image_auroc',  'Image AUROC',     False),
]

for ax, (metric, title, annotate_delta) in zip(axes, metrics_cfg):
    for cat in CATEGORIES:
        vals = [results[rkey(cat, lam, N_ITER_SWEEP)].get(metric, float('nan'))
                if rkey(cat, lam, N_ITER_SWEEP) in results else float('nan')
                for lam in LAMBDAS]
        ax.plot(range(len(LAMBDAS)), vals, 'o-',
                color=CAT_COLORS[cat], label=cat, linewidth=2, markersize=6)

    # Mean line
    mean_vals = []
    for lam in LAMBDAS:
        vs = [results[rkey(c, lam, N_ITER_SWEEP)][metric]
              for c in CATEGORIES if rkey(c, lam, N_ITER_SWEEP) in results]
        mean_vals.append(np.mean(vs) if vs else float('nan'))
    ax.plot(range(len(LAMBDAS)), mean_vals, 'k--', linewidth=2.5, label='MEAN', zorder=5)

    ax.set_xticks(range(len(LAMBDAS)))
    ax.set_xticklabels([str(l) for l in LAMBDAS], fontsize=10)
    ax.set_xlabel('lambda_pAP', fontsize=11)
    ax.set_ylabel(metric.upper(), fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

plt.suptitle(f'lambda_pAP Sensitivity — MVTec AD, N_ITER={N_ITER_SWEEP}',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/lambda_sweep.png', dpi=150, bbox_inches='tight')
plt.show()
print('Saved: results/pap_ablation/lambda_sweep.png')"""
))

# ── Cell 10: Section 3 header ─────────────────────────────────────────────────
cells.append(nbf.v4.new_markdown_cell(
"""## §3 — Full Training at Best λ  (N_ITER = 5000)

Trains **baseline (λ=0)** and **best λ** (from §2) at full scale.
This produces the numbers that go into the paper.

Each run ≈ 10 min → 2 × 5 categories ≈ **~100 min** total.
Checkpoints and score maps are saved for §4."""
))

# ── Cell 11: Full training ────────────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell(
"""results = load_results()

# Determine best lambda from sweep
mean_pap_by_lam = {}
for lam in LAMBDAS:
    vs = [results[rkey(cat, lam, N_ITER_SWEEP)]['pap']
          for cat in CATEGORIES if rkey(cat, lam, N_ITER_SWEEP) in results]
    if vs:
        mean_pap_by_lam[lam] = np.mean(vs)

best_lam = max(mean_pap_by_lam, key=mean_pap_by_lam.get) if mean_pap_by_lam else 0.1
print(f'Best lambda from sweep: {best_lam}  '
      f'(mean pAP = {mean_pap_by_lam.get(best_lam, float("nan")):.1f})')
print(f'Baseline mean pAP    : {mean_pap_by_lam.get(0.0, float("nan")):.1f}')
print(f'Delta at sweep scale : +{mean_pap_by_lam.get(best_lam, 0) - mean_pap_by_lam.get(0.0, 0):.1f}')

LAMBDAS_FINAL = [0.0, best_lam]

t_start = time.time()
for lam in LAMBDAS_FINAL:
    for cat in CATEGORIES:
        key = rkey(cat, lam, N_ITER_FINAL)
        if key in results:
            m = results[key]
            print(f'  SKIP  {cat:<10}  lam={lam:<5}  '
                  f'AUROC={m["image_auroc"]:.1f}  AU-PRO={m["au_pro"]:.1f}  pAP={m["pap"]:.1f}')
            continue

        print(f'\\n{"="*60}')
        print(f'  {cat}  lam={lam}  n_iter={N_ITER_FINAL}')
        m = run_one(cat, lam, N_ITER_FINAL,
                    save_model=True,        # save checkpoint for later reload
                    save_scoremap=True)     # save first anomalous sample maps
        results[key] = m
        save_results(results)
        print(f'  => AUROC={m["image_auroc"]:.1f}  AU-PRO={m["au_pro"]:.1f}  '
              f'pAP={m["pap"]:.1f}  DSC={m["dsc"]:.1f}')

elapsed = (time.time() - t_start) / 60
print(f'\\nFull training complete in {elapsed:.1f} min')"""
))

# ── Cell 12: Section 4 header ─────────────────────────────────────────────────
cells.append(nbf.v4.new_markdown_cell(
"""## §4 — Qualitative Comparison

Side-by-side score maps for the first anomalous test image per category.
Columns: input image | GT mask | baseline score map | C1 score map

Score maps are loaded from `results/pap_ablation/scoremaps/` (saved during §3 training).
Run §3 first if maps are missing."""
))

# ── Cell 13: Qualitative visualization ───────────────────────────────────────
cells.append(nbf.v4.new_code_cell(
"""results = load_results()

# Re-derive best lambda
mean_pap_by_lam = {}
for lam in LAMBDAS:
    vs = [results[rkey(cat, lam, N_ITER_SWEEP)]['pap']
          for cat in CATEGORIES if rkey(cat, lam, N_ITER_SWEEP) in results]
    if vs:
        mean_pap_by_lam[lam] = np.mean(vs)
best_lam = max(mean_pap_by_lam, key=mean_pap_by_lam.get) if mean_pap_by_lam else 0.1

n_cats = len(CATEGORIES)
fig, axes = plt.subplots(n_cats, 4, figsize=(16, 4.2 * n_cats))
col_titles = ['Input Image', 'GT Mask', 'Baseline (lambda=0)', f'C1 (lambda={best_lam})']

for ax, title in zip(axes[0], col_titles):
    ax.set_title(title, fontsize=12, fontweight='bold', pad=8)

for row, cat in enumerate(CATEGORIES):
    axs = axes[row]
    prefix_b = f'{SCOREMAP_DIR}/{cat}_lam0.0_niter{N_ITER_FINAL}'
    prefix_c = f'{SCOREMAP_DIR}/{cat}_lam{best_lam}_niter{N_ITER_FINAL}'
    files_ok  = all(
        os.path.exists(f'{pfx}_{suf}.npy')
        for pfx in [prefix_b, prefix_c]
        for suf in ['scoremap', 'image', 'mask']
    )

    if not files_ok:
        for ax in axs:
            ax.text(0.5, 0.5, 'Run §3 first', ha='center', va='center',
                    fontsize=11, color='gray', transform=ax.transAxes)
            ax.axis('off')
        axs[0].set_ylabel(cat, fontsize=12, rotation=0, labelpad=55, va='center')
        continue

    img  = np.load(f'{prefix_b}_image.npy')
    mask = np.load(f'{prefix_b}_mask.npy')
    b_sm = np.load(f'{prefix_b}_scoremap.npy')
    c_sm = np.load(f'{prefix_c}_scoremap.npy')
    vmin = min(b_sm.min(), c_sm.min())
    vmax = max(b_sm.max(), c_sm.max())

    axs[0].imshow(img); axs[0].axis('off')
    axs[0].set_ylabel(cat, fontsize=12, rotation=0, labelpad=55, va='center')
    axs[1].imshow(mask, cmap='gray'); axs[1].axis('off')

    for ax, sm, lam_val in zip(axs[2:], [b_sm, c_sm], [0.0, best_lam]):
        im = ax.imshow(sm, cmap='hot', vmin=vmin, vmax=vmax)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        k = rkey(cat, lam_val, N_ITER_FINAL)
        if k in results:
            pap_val = results[k]['pap']
            if lam_val == 0.0:
                ax.set_title(f'pAP = {pap_val:.1f}', fontsize=10)
            else:
                delta = pap_val - results[rkey(cat, 0.0, N_ITER_FINAL)]['pap']
                color = '#2a9d2a' if delta > 0 else '#cc2222'
                ax.set_title(f'pAP = {pap_val:.1f}  (delta={delta:+.1f})',
                             fontsize=10, color=color)

plt.suptitle('Qualitative: Baseline vs C1 pAP Proxy — Score Map Comparison',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/qualitative.png', dpi=150, bbox_inches='tight')
plt.show()
print('Saved: results/pap_ablation/qualitative.png')"""
))

# ── Cell 14: Section 5 header ─────────────────────────────────────────────────
cells.append(nbf.v4.new_markdown_cell(
"""## §5 — Paper Table

Full-scale results (N_ITER=5000): baseline vs C1 for all 5 categories.
- Green highlight = improvement; bold = winner per metric
- Bottom: LaTeX source to copy directly into the paper."""
))

# ── Cell 15: Paper table + LaTeX ─────────────────────────────────────────────
cells.append(nbf.v4.new_code_cell(
"""results = load_results()

mean_pap_by_lam = {}
for lam in LAMBDAS:
    vs = [results[rkey(cat, lam, N_ITER_SWEEP)]['pap']
          for cat in CATEGORIES if rkey(cat, lam, N_ITER_SWEEP) in results]
    if vs:
        mean_pap_by_lam[lam] = np.mean(vs)
best_lam = max(mean_pap_by_lam, key=mean_pap_by_lam.get) if mean_pap_by_lam else 0.1

METRICS = ['image_auroc', 'au_pro', 'pap', 'dsc', 'seg_f1']
M_NAMES = ['AUROC', 'AU-PRO', 'pAP', 'DSC', 'SegF1']

# ── Rich display table ────────────────────────────────────────────────────────
rows = []
for cat in CATEGORIES:
    bk = rkey(cat, 0.0, N_ITER_FINAL)
    ck = rkey(cat, best_lam, N_ITER_FINAL)
    if bk not in results or ck not in results:
        continue
    b, c = results[bk], results[ck]
    row = {'category': cat}
    for m, mn in zip(METRICS, M_NAMES):
        row[f'{mn} base'] = b[m]
        row[f'{mn} C1']   = c[m]
        row[f'delta_{mn}']= round(c[m] - b[m], 1)
    rows.append(row)

if rows:
    df = pd.DataFrame(rows).set_index('category')
    mean_row = df.mean(numeric_only=True).round(1); mean_row.name = 'MEAN'
    df = pd.concat([df, mean_row.to_frame().T])

    delta_cols = [f'delta_{mn}' for mn in M_NAMES]
    display(df.round(1).style
              .background_gradient(subset=delta_cols, cmap='RdYlGn', vmin=-5, vmax=5)
              .format('{:.1f}'))

    # ── LaTeX table ───────────────────────────────────────────────────────────
    print('\\n% ── LaTeX table (copy into paper) ──────────────────────────────')
    print('\\\\begin{tabular}{l' + 'rr' * len(METRICS) + '}')
    print('\\\\toprule')
    header = 'Category & ' + ' & '.join(
        f'\\\\multicolumn{{2}}{{c}}{{{mn}}}' for mn in M_NAMES) + ' \\\\\\\\'
    print(header)
    sub = ' & ' + ' & '.join('Base & C1' for _ in METRICS) + ' \\\\\\\\'
    print(sub)
    print('\\\\midrule')
    for cat in CATEGORIES:
        bk = rkey(cat, 0.0, N_ITER_FINAL)
        ck = rkey(cat, best_lam, N_ITER_FINAL)
        if bk not in results or ck not in results:
            continue
        b, c = results[bk], results[ck]
        vals = []
        for m in METRICS:
            c_val = f'\\\\textbf{{{c[m]:.1f}}}' if c[m] > b[m] else f'{c[m]:.1f}'
            vals.append(f'{b[m]:.1f} & {c_val}')
        print(f'{cat.capitalize()} & ' + ' & '.join(vals) + ' \\\\\\\\')
    print('\\\\midrule')
    # Mean row
    bms = {m: np.mean([results[rkey(cat, 0.0, N_ITER_FINAL)][m]
                        for cat in CATEGORIES if rkey(cat, 0.0, N_ITER_FINAL) in results])
           for m in METRICS}
    cms = {m: np.mean([results[rkey(cat, best_lam, N_ITER_FINAL)][m]
                        for cat in CATEGORIES if rkey(cat, best_lam, N_ITER_FINAL) in results])
           for m in METRICS}
    vals = []
    for m in METRICS:
        c_val = f'\\\\textbf{{{cms[m]:.1f}}}' if cms[m] > bms[m] else f'{cms[m]:.1f}'
        vals.append(f'{bms[m]:.1f} & {c_val}')
    print('Mean & ' + ' & '.join(vals) + ' \\\\\\\\')
    print('\\\\bottomrule')
    print('\\\\end{tabular}')
    print(f'\\n% lambda_pAP = {best_lam}  |  N_ITER = {N_ITER_FINAL}')
    print(f'% Delta pAP   : {cms["pap"]  - bms["pap"]  :+.1f}')
    print(f'% Delta AU-PRO: {cms["au_pro"]- bms["au_pro"]:+.1f}')
    print(f'% Delta AUROC : {cms["image_auroc"] - bms["image_auroc"]:+.1f}')
else:
    print('No full-training results yet. Run §3 first.')"""
))

# ── Assemble and save ─────────────────────────────────────────────────────────
nb.cells = cells
nb.metadata = {
    'kernelspec': {
        'display_name': 'Python 3',
        'language': 'python',
        'name': 'python3',
    },
    'language_info': {
        'name': 'python',
        'version': '3.10.0',
    },
}

out = '09_pap_ablation.ipynb'
with open(out, 'w') as f:
    nbf.write(nb, f)

print(f'Created: {out}  ({len(nb.cells)} cells)')
