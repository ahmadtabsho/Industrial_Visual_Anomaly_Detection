"""Generate VisA/BTAD dataset figures in the same style as the MVTec ones.

Outputs (in outputs/):
  visa_categories_anomalous.png  - one anomalous sample + GT mask per VisA category
  btad_categories_anomalous.png  - same for the 3 BTAD categories
  visa_btad_distribution.png     - normal vs anomalous test counts, both datasets

Usage: /home/tab/miniconda3/envs/ai-clean/bin/python scripts/make_dataset_figures.py
"""
import csv
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VISA = os.path.join(ROOT, 'datasets', 'VisA_anomaly_detection')
BTAD = os.path.join(ROOT, 'datasets', 'BTAD', 'BTech_Dataset_transformed')
OUT = os.path.join(ROOT, 'outputs')

def overlay(img_path, mask_path, size=256, color=(255, 0, 255)):
    # magenta fill + contour: visible on the green/cyan objects of VisA & BTAD
    img = Image.open(img_path).convert('RGB').resize((size, size), Image.BICUBIC)
    arr = np.asarray(img).astype(float)
    if mask_path and os.path.exists(mask_path):
        m = Image.open(mask_path).convert('L').resize((size, size), Image.NEAREST)
        m = np.asarray(m) > 0
        col = np.array(color, float)
        arr[m] = 0.55 * arr[m] + 0.45 * col
        dil = m.copy()
        for dx in (-2, -1, 1, 2):
            dil |= np.roll(m, dx, 0) | np.roll(m, dx, 1)
        arr[dil & ~m] = col
    return arr.astype(np.uint8)

# ---------------- VisA ----------------
rows = list(csv.DictReader(open(os.path.join(VISA, 'split_csv', '1cls.csv'))))
cats = sorted({r['object'] for r in rows})
counts = {c: [0, 0] for c in cats}   # [normal, anomaly] in test
candidates = {c: [] for c in cats}
for r in rows:
    if r['split'] != 'test':
        continue
    if r['label'] == 'normal':
        counts[r['object']][0] += 1
    else:
        counts[r['object']][1] += 1
        if r['mask'] and len(candidates[r['object']]) < 40:
            candidates[r['object']].append((os.path.join(VISA, r['image']),
                                            os.path.join(VISA, r['mask'])))

def mask_frac(path, size=128):
    m = Image.open(path).convert('L').resize((size, size), Image.NEAREST)
    return (np.asarray(m) > 0).mean()

def median_sample(cands):
    scored = sorted((mask_frac(mk), im, mk) for im, mk in cands)
    return scored[len(scored) // 2][1:]

sample = {c: median_sample(candidates[c]) for c in cats}

fig, axes = plt.subplots(3, 4, figsize=(12, 9.4))
fig.suptitle('One anomalous sample + GT mask per VisA category', fontsize=12, y=0.99)
for ax, c in zip(axes.flat, cats):
    ax.imshow(overlay(*sample[c])); ax.set_title(c, fontsize=9); ax.axis('off')
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(OUT, 'visa_categories_anomalous.png'), dpi=150)
plt.close(fig)

# ---------------- BTAD ----------------
bcats = ['01', '02', '03']
bcounts = {}
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
fig.suptitle('One anomalous sample + GT mask per BTAD category', fontsize=12)
for ax, c in zip(axes, bcats):
    ko_dir = os.path.join(BTAD, c, 'test', 'ko')
    ok_dir = os.path.join(BTAD, c, 'test', 'ok')
    gt_dir = os.path.join(BTAD, c, 'ground_truth', 'ko')
    kos = sorted(os.listdir(ko_dir))
    bcounts[c] = [len(os.listdir(ok_dir)), len(kos)]
    cands = []
    for k in kos[:40]:
        stem = os.path.splitext(k)[0]
        mk = next((os.path.join(gt_dir, stem + e) for e in ('.png', '.bmp')
                   if os.path.exists(os.path.join(gt_dir, stem + e))), None)
        if mk:
            cands.append((os.path.join(ko_dir, k), mk))
    img, mask = median_sample(cands)
    ax.imshow(overlay(img, mask)); ax.set_title(f'category {c}', fontsize=10); ax.axis('off')
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(OUT, 'btad_categories_anomalous.png'), dpi=150)
plt.close(fig)

# ---------------- distributions ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2),
                               gridspec_kw={'width_ratios': [4, 1.15]})
x = np.arange(len(cats)); w = 0.38
ax1.bar(x - w/2, [counts[c][0] for c in cats], w, label='Normal', color='#4c8bbf')
ax1.bar(x + w/2, [counts[c][1] for c in cats], w, label='Anomalous', color='#b5532a')
ax1.set_xticks(x); ax1.set_xticklabels(cats, rotation=40, ha='right', fontsize=8)
ax1.set_ylabel('Number of test images')
ax1.set_title('VisA (1cls split) — test set distribution per category', fontsize=10, fontweight='bold')
ax1.legend(); ax1.grid(axis='y', alpha=0.3)

xb = np.arange(len(bcats))
ax2.bar(xb - w/2, [bcounts[c][0] for c in bcats], w, label='Normal', color='#4c8bbf')
ax2.bar(xb + w/2, [bcounts[c][1] for c in bcats], w, label='Anomalous', color='#b5532a')
ax2.set_xticks(xb); ax2.set_xticklabels(bcats)
ax2.set_title('BTAD — test set distribution', fontsize=10, fontweight='bold')
ax2.legend(fontsize=8); ax2.grid(axis='y', alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(OUT, 'visa_btad_distribution.png'), dpi=150)
plt.close(fig)

print('VisA test counts:', {c: tuple(v) for c, v in counts.items()})
print('BTAD test counts:', bcounts)
print('saved 3 figures')
