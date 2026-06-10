"""Generate the report figures (run with the ai-clean env python).

Outputs (in outputs/):
  report_pixauroc_vs_pap.png  - central results figure (scatter + per-dataset bars)
  fig_pipeline.png            - overall pipeline diagram (Report 3.1)
  fig_c1_loop.png             - Contribution 1 training loop diagram (Report 3.3)

All numbers are transcribed from Report_DRAFT.md / results JSONs - keep them in sync.
Usage: /home/tab/miniconda3/envs/ai-clean/bin/python scripts/make_report_figures.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os

os.makedirs('outputs', exist_ok=True)

# --------------------------------------------------------------------------
# Figure 1: scatter + bars (results/01_06_results.json + repro_eval_2026-06-08)
# --------------------------------------------------------------------------
groupA = {  # never see real anomalies during training (MVTec AD: pix_auroc, pap)
    'KAIST Dual-KD':    (88.40, 20.72, '#1f77b4'),
    'KAIST + pAP (C1)': (90.20, 26.31, '#d62728'),
    'PA-CLIP (0-shot)': (74.03,  6.91, '#ff7f0e'),
}
groupB = {  # few-shot: 4 normal + 4 real anomalous images (with masks)
    'MadCLIP (4-shot)': (95.97, 58.88, '#2ca02c'),
    'MADPOT (4-shot)':  (87.27, 50.56, '#9467bd'),
}
unias_pub = (98.22, 65.12)   # published, WACV 2025
gcaflow_px = 98.4            # published pixel AUROC; pAP not reported

pap_bars = {  # method: ((MVTec, VisA, BTAD) pAP, color, is_fewshot)
    'KAIST Dual-KD':    ((20.72,  8.68, 22.44), '#1f77b4', False),
    'KAIST + pAP (C1)': ((26.31, 13.01, 32.19), '#d62728', False),
    'PA-CLIP (0-shot)': (( 6.91,  2.23,  4.96), '#ff7f0e', False),
    'MadCLIP (4-shot)': ((58.88, 29.05, 57.65), '#2ca02c', True),
    'MADPOT (4-shot)':  ((50.56, 20.71, 50.36), '#9467bd', True),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))
lims = [0, 102]
ax1.plot(lims, lims, '--', color='gray', lw=1)
for name, (px, pap, c) in groupA.items():
    ax1.scatter(px, pap, s=150, color=c, marker='o', zorder=3)
    ax1.annotate(name, (px, pap), xytext=(-8, 9), textcoords='offset points',
                 fontsize=9, ha='right')
for name, (px, pap, c) in groupB.items():
    ax1.scatter(px, pap, s=150, color=c, marker='s', zorder=3)
    ax1.annotate(name, (px, pap), xytext=(-8, 9), textcoords='offset points',
                 fontsize=9, ha='right')
ax1.scatter(*unias_pub, s=150, facecolor='none', edgecolor='black', lw=2,
            marker='o', zorder=3)
ax1.annotate('UniAS* (published)', unias_pub, xytext=(-8, 9),
             textcoords='offset points', fontsize=9, ha='right')
ax1.axvline(gcaflow_px, color='black', ls=':', lw=1.2)
ax1.annotate('GCAFlow* Pixel AUROC 98.4\n(pAP not reported)', (gcaflow_px, 6),
             fontsize=8, ha='right', rotation=90, va='bottom', xytext=(-6, 0),
             textcoords='offset points')
handles = [
    Line2D([], [], marker='o', ls='', color='gray', ms=10,
           label='circles: no real anomalies at training\n(one-class / zero-shot)'),
    Line2D([], [], marker='s', ls='', color='gray', ms=10,
           label='squares: few-shot - sees 4 real anomalies\n+ masks (held out from test set)'),
    Line2D([], [], ls='--', color='gray', label='pAP = Pixel AUROC (ideal)'),
]
ax1.legend(handles=handles, loc='upper left', fontsize=8)
ax1.set_xlim(60, 102); ax1.set_ylim(0, 102)
ax1.set_xlabel('Pixel AUROC (%)'); ax1.set_ylabel('pixel AP - pAP (%)')
ax1.set_title('Pixel AUROC vs pAP on MVTec AD\nevery method sits far below the diagonal')
ax1.grid(alpha=0.3)

datasets = ['MVTec AD', 'VisA', 'BTAD']
x = np.arange(len(datasets)); w = 0.16
for i, (name, (vals, color, fewshot)) in enumerate(pap_bars.items()):
    ax2.bar(x + (i - 2) * w, vals, w, label=name, color=color,
            hatch='//' if fewshot else None, edgecolor='white')
ax2.set_xticks(x); ax2.set_xticklabels(datasets)
ax2.set_ylabel('pixel AP - pAP (%)')
ax2.set_title('pAP per dataset (measured methods)\nhatched bars = few-shot with anomaly supervision')
ax2.legend(fontsize=8); ax2.grid(axis='y', alpha=0.3)

fig.suptitle('Methods marked * are published figures, not measured by us. '
             'Few-shot methods use 4 normal + 4 anomalous support images (anomalous ones excluded from evaluation).',
             y=0.02, fontsize=8, style='italic')
fig.tight_layout(rect=[0, 0.05, 1, 1])
fig.savefig('outputs/report_pixauroc_vs_pap.png', dpi=160)
plt.close(fig)

# --------------------------------------------------------------------------
# Diagram helpers
# --------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc, ec='0.3', fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012',
                                fc=fc, ec=ec, lw=1.1))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal')

def arrow(ax, x1, y1, x2, y2, color='0.2', lw=1.4, ls='-'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=14, color=color, lw=lw,
                                 linestyle=ls, shrinkA=2, shrinkB=2))

# --------------------------------------------------------------------------
# Figure 2: overall pipeline (Report 3.1) - backbone named inside each row
# --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13.5, 6.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')

box(ax, 2, 42, 11, 16, 'Input\nimage', '#e8e8e8', bold=True, fs=9.5)

ax.add_patch(FancyBboxPatch((18, 8), 49, 84, boxstyle='round,pad=0.012',
                            fc='#f7f7ee', ec='0.6', lw=1.0, linestyle='--'))
ax.text(42.5, 95.5, 'Frozen backbone [F] + method-specific module - one per paradigm',
        ha='center', fontsize=9.5, fontweight='bold')

rows = [
    (78, '#cfe3f7', 'Knowledge Distillation - KAIST Dual-KD\n[F] DINOv2-ViT-B/14 teacher  +  two trainable students\n(Enc-Dec & Enc-Enc)  ->  discrepancy maps -> Noisy-OR'),
    (60, '#d6efd6', 'Normalizing Flows - GCAFlow\n[F] WideResNet-50 features  +  trainable H-Flow + GCA\nanomaly = negative log-likelihood'),
    (42, '#e6dcf2', 'Transformer-CNN hybrid - UniAS\n[F] EfficientNet (stages 1-4)  +  trainable transformer + MGG-CNN\nmulti-scale reconstruction residuals'),
    (24, '#fde9cf', 'Vision-Language (zero-shot) - PA-CLIP\n[F] CLIP ViT image encoder  +  dual memory bank (PAD)\nnothing is trained'),
    (10, '#fcd9d9', 'Vision-Language (few-shot) - MadCLIP / MADPOT\n[F] CLIP ViT image encoder  +  trainable adapters & prompts\n+ 4 normal & 4 anomalous support images'),
]
for y, c, t in rows:
    box(ax, 19.5, y, 46, 12, t, c, fs=7.8)

for y, _, _ in rows:
    arrow(ax, 13, 50, 19.5, y + 6)

box(ax, 71, 38, 11, 24, 'Anomaly map\nA(p)\n+\nimage score\ns', '#fff3c4', bold=True, fs=8.5)
for y, _, _ in rows:
    arrow(ax, 65.5, y + 6, 71, 50)

box(ax, 86, 30, 12, 40, 'Unified\nevaluation\nharness\n\nImage AUROC\nPixel AUROC\nAU-PRO\npAP\nSegF1\nimg/s', '#d9f2ef', bold=True, fs=8.5)
arrow(ax, 82, 50, 86, 50)

ax.text(50, 2, '[F] = frozen, pretrained, never updated. Only the module after the backbone is trained '
               '(PA-CLIP trains nothing). All methods share one output interface and one harness.',
        ha='center', fontsize=8, style='italic')
fig.tight_layout()
fig.savefig('outputs/fig_pipeline.png', dpi=170, bbox_inches='tight')
plt.close(fig)

# --------------------------------------------------------------------------
# Figure 3: Contribution 1 training loop (Report 3.3)
# --------------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(11, 4.6))
ax2.set_xlim(0, 100); ax2.set_ylim(0, 100); ax2.axis('off')

box(ax2, 2, 62, 14, 20, 'Normal\ntraining image', '#e8e8e8', bold=True, fs=8.5)
box(ax2, 22, 62, 20, 20, 'DTD texture overlay\n(CutPaste / DRAEM\nstyle)', '#fde9cf', fs=8.5)
box(ax2, 48, 74, 18, 14, 'Pseudo-anomalous\nimage', '#fcd9d9', fs=8.5)
box(ax2, 48, 52, 18, 14, 'Pseudo mask  y\n(known by\nconstruction)', '#fcd9d9', fs=8.5)
box(ax2, 72, 68, 22, 22, 'KAIST Dual-KD\nstudents (trainable)\nteacher frozen\n-> score map  s', '#cfe3f7', bold=True, fs=8.5)

box(ax2, 40, 12, 26, 22, 'Soft-ranking pAP proxy\n$L_{pAP} = 1-\\widehat{AP}(s,y)$\n(sigmoid soft rank, $\\tau=0.1$,\n<=1024 pixels sampled)', '#e6dcf2', fs=8.5)
box(ax2, 8, 12, 24, 22, 'Distillation loss\n$L_{distill}$ (cosine,\nteacher vs students,\nnormal images)', '#d6efd6', fs=8.5)
box(ax2, 72, 12, 24, 22, '$L_{total} = L_{distill} + 0.1\\,L_{pAP}$\n\nbackprop to students only', '#fff3c4', bold=True, fs=8.5)

arrow(ax2, 16, 72, 22, 72)
arrow(ax2, 42, 72, 48, 81)
arrow(ax2, 42, 72, 48, 59)
arrow(ax2, 66, 81, 72, 80)
arrow(ax2, 83, 68, 60, 34)
arrow(ax2, 57, 52, 53, 34)
arrow(ax2, 32, 23, 40, 23)
arrow(ax2, 66, 23, 72, 23)
arrow(ax2, 84, 34, 84, 68, ls=':', color='#b30000')
ax2.text(85.5, 50, 'backprop', fontsize=8, color='#b30000', rotation=90, va='center')

ax2.text(50, 2, 'Contribution 1: the unsupervised contract is preserved - supervision comes only from synthetic masks.',
         ha='center', fontsize=8, style='italic')
fig2.tight_layout()
fig2.savefig('outputs/fig_c1_loop.png', dpi=170, bbox_inches='tight')
plt.close(fig2)

print('All report figures regenerated in outputs/')
