<div align="center">

# Industrial Visual Anomaly Detection
### Comparing Detection Paradigms Under One Protocol, a Differentiable pAP Loss, and a Medical→Industrial Few-Shot Transfer Study

**Ahmad Tabsho** (VR548991)
University of Verona · Dept. Engineering for Innovation Medicine · Computer Vision & Deep Learning · AY 2025–2026

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Datasets](https://img.shields.io/badge/Datasets-MVTec%20AD%20·%20VisA%20·%20BTAD-4c9)](#-datasets)

</div>

---

## Abstract

In industrial visual anomaly detection (AD), defects must be found **and localized** using
only defect-free images at training time — real defects are rare, varied, and expensive to
label. A well-known pathology of the field is that **image AUROC saturates near 100% while
pixel localization stays poor**: UniAS, for instance, reports 98.2% pixel AUROC alongside
only 65.1 pAP on MVTec AD.

This project does three things:

1. **Unified evaluation.** One harness computes **six metrics** (Image AUROC, Pixel AUROC,
   AU-PRO, pAP, SegF1, throughput) and is applied to four methods spanning four paradigms —
   **KAIST Dual-KD** (knowledge distillation), **GCAFlow** (normalizing flows), **UniAS**
   (transformer–CNN hybrid), and **PA-CLIP** (vision-language, zero-shot) — across **MVTec AD,
   VisA, and BTAD (30 categories)**. Every number is labelled *measured-by-us* or *cited-from-paper*.

2. **A differentiable pAP proxy loss** (Contribution 1). A sigmoid soft-ranking approximation
   of Average Precision, supervised by synthetic pseudo-anomaly masks, added to KAIST Dual-KD.
   It improves **every** localization metric — **+5.5 pAP, +5.5 AU-PRO, +6.3 SegF1** averaged
   over 30 categories — with **no** image-level regression.

3. **A medical→industrial transfer study.** The first evaluation of two University-of-Verona
   lab methods, **MadCLIP** and **MADPOT**, on industrial benchmarks. With only **4 normal +
   4 anomalous** support images per category, MadCLIP reaches the best localization measured
   in the whole project (91.1 image AUROC / 46.8 pAP overall).

> **Headline finding.** *Never report AUROC alone.* Once you look at pAP, the ranking of
> methods changes completely — and a loss that optimizes pAP directly beats one that only
> optimizes feature similarity, under an identical budget.

---

## Table of Contents

- [Motivation](#-motivation)
- [Methods](#-methods)
- [Datasets](#-datasets)
- [Metrics — and why six of them](#-metrics--and-why-six-of-them)
- [Results](#-results)
  - [MVTec AD (focus)](#mvtec-ad--focus-dataset)
  - [VisA & BTAD](#visa--btad)
  - [Contribution 1: pAP proxy loss](#contribution-1--pap-proxy-loss)
  - [Contribution 2: VIB (negative result)](#contribution-2--vib-negative-result)
  - [Medical→industrial transfer](#medicalindustrial-transfer)
- [Repository structure](#-repository-structure)
- [Reproducing](#-reproducing)
- [Caveats & honesty notes](#-caveats--honesty-notes)
- [Citation](#-citation)

---

## 🎯 Motivation

Anomaly detection is done in the **one-class unsupervised** setting: train on normal images
only, then at test time classify each image *and* produce a pixel-level anomaly map. Tuning
hyperparameters on the test set is forbidden.

Comparing published methods is hard because papers use **different backbones, resolutions,
training budgets, and even different metrics**. GCAFlow reports only image/pixel AUROC; UniAS
skips BTAD and hides image AUROC in its supplement. And all of them train with losses (cosine
distillation, NLL, MSE) that are **not aligned** with the metric that actually reflects
localization quality — pixel Average Precision (pAP).

<div align="center">
<img src="outputs/fig_pipeline.png" width="88%" alt="Unified pipeline: frozen backbone → method-specific module → (anomaly map + image score) → six-metric harness"/>
<br/>
<em>Every method keeps its backbone frozen, exposes the same output interface
(anomaly map + image score), and is scored by the same harness — this is what makes
the comparison meaningful.</em>
</div>

---

## 🧠 Methods

One representative method per paradigm, plus the two lab methods for the transfer study.

| Method | Paradigm | Backbone | Setting | One-line intuition |
|---|---|---|---|---|
| **KAIST Dual-KD** <br>(arXiv:2509.24448) | Knowledge distillation | DINOv2-ViT-B/14 (frozen) | one-class | Anomaly = where two heterogeneous students *cannot imitate* the teacher (Noisy-OR fusion). |
| **GCAFlow** <br>(Sensors 2025) | Normalizing flows | WideResNet-50 | one-class | Anomaly = a feature the density model finds *improbable* (H-Flow + Global Channel Attention). |
| **UniAS** <br>(arXiv:2501.12295) | Transformer–CNN hybrid | EfficientNet | one-for-all | Anomaly = what a normal-trained reconstructor *cannot rebuild* at any scale (MGG-CNN, product fusion). |
| **PA-CLIP** <br>(arXiv:2503.01292) | Vision-language | CLIP | **zero-shot** | Anomaly = closer to a *pseudo-anomaly* memory bank than to the *normal* bank (PAD differential score). |
| **MadCLIP** ⭐ <br>(arXiv:2506.23810) | VLM, medical | CLIP (dual-branch adapters) | **4-shot** | Anomaly = a patch matching the learned *abnormal* branch better than the *normal* one (SigLIP loss). |
| **MADPOT** ⭐ <br>(arXiv:2507.06733) | VLM, medical | CLIP + POT | **4-shot** | Anomaly = patches the *normal* prompt set cannot explain (Partial Optimal Transport alignment). |

⭐ = University of Verona lab methods (Shiri, Beyan, Murino), evaluated on industrial data here for the first time.
A **PatchCore** (WRN-50 coreset) baseline was implemented in Phase 0 as a sanity check (~99% image AUROC on MVTec AD).

### Contribution 1 — Differentiable pAP proxy loss

Average Precision is non-differentiable (it depends on a discrete pixel ranking). Following
the AP-Loss idea (Chen et al., CVPR 2019), the hard rank of pixel *i* is replaced by a
**sigmoid soft rank**:

```
R_i = Σ_j  σ((s_j − s_i)/τ) · y_j          τ = 0.1
```

from which a soft precision → a differentiable AP̂ → the loss `L_pAP = 1 − AP̂`, added to the
KD objective as `L_total = L_distill + λ·L_pAP` (λ = 0.1). Supervision comes from **synthetic
pseudo-anomaly masks** (DTD texture patches pasted onto normal images, CutPaste/DRAEM style),
so the unsupervised contract is preserved — no real anomaly is ever seen. Up to 1,024 pixels
are subsampled per map to bound the N×N ranking cost. → [`src/losses/pap_proxy.py`](src/losses/pap_proxy.py)

<div align="center">
<img src="outputs/fig_c1_loop.png" width="80%" alt="C1 training loop: normal image → DTD overlay → pseudo mask → students → soft-ranking pAP proxy loss"/>
</div>

---

## 📦 Datasets

Three industrial benchmarks covering three difficulty levels. All counts verified on local copies.

| Dataset | Categories | Train (normal) | Test (normal + anomalous) | Role |
|---|:--:|:--:|:--:|---|
| **MVTec AD** (CVPR 2019) | 15 | 3,629 | 467 + 1,258 | **Primary / focus of analysis** |
| **VisA** (ECCV 2022, `1cls` split) | 12 | 8,659 | 962 + 1,200 | Primary — hardest localization |
| **BTAD** (ISIE 2021) | 3 | 1,799 | 451 + 290 | Primary — real production data |
| MVTec AD 2 (CVPR-W 2025) | 8 | — | — | Stretch goal — *not attempted*, future work |

A property that drives the whole evaluation story: **anomalous pixels are a tiny fraction of
all test pixels**, and ~half of test images contain no defect at all. This extreme imbalance
is exactly why pixel AUROC saturates and pAP is informative.

<div align="center">
<img src="outputs/all_categories_anomalous.png" width="88%" alt="One anomalous sample per MVTec AD category with ground-truth mask overlaid"/>
<br/>
<em>One anomalous sample per MVTec AD category, ground truth overlaid — 73 defect types across scratches, dents, contamination, missing parts, and structural deformations.</em>
</div>

---

## 📏 Metrics — and why six of them

Every method outputs `(image_score, anomaly_map)` → one harness ([`src/metrics/evaluation.py`](src/metrics/evaluation.py)).

| Metric | Level | What it rewards | What fools it |
|---|---|---|---|
| **Image AUROC** | image | ranking defective images above good ones | saturates ≥ 98%; says nothing about *where* |
| **Pixel AUROC** | pixel | ranking defect pixels above normal ones | class imbalance — stays high even for blurry maps |
| **AU-PRO** | pixel | finding *every* defect region equally (small ones count) | oracle FPR cap (0.3) |
| **pAP** ⭐ | pixel | precision under imbalance — every false-positive pixel hurts | hard to fool → **primary localization metric** |
| **SegF1** | pixel | best achievable binary segmentation (RoBiS protocol) | oracle-optimal threshold |
| **Throughput** | system | images/sec — can it keep up with a line? | GPU-dependent (within-run only) |

Each metric can be fooled *alone* (image AUROC by UniAS-style good-detection/bad-localization;
pixel AUROC by imbalance; SegF1 by its oracle threshold). **Together they cannot all be fooled
at once.** pAP is the single most informative localization number — which is why Contribution 1
optimizes it directly.

<div align="center">
<img src="outputs/report_pixauroc_vs_pap.png" width="70%" alt="Pixel AUROC vs pAP scatter — high AUROC does not imply high pAP"/>
<br/>
<em>The saturation gap: high pixel AUROC does <b>not</b> imply high pAP.</em>
</div>

---

## 📊 Results

**Two comparison groups**, kept visibly separate in every table because supervision differs:

- **Group A — no real anomaly ever seen at training:** KAIST Dual-KD, GCAFlow, UniAS (one-class),
  PA-CLIP (zero-shot), C1 (one-class + *synthetic* pseudo-anomalies). Comparisons inside the group
  are like-for-like.
- **Group B — few-shot:** MadCLIP, MADPOT see **4 normal + 4 real anomalous** support images
  (with masks; held out from the test set — no leakage). These see what real defects look like.

**Source of every number** — `ours` = measured on a single **RTX 4060 Laptop (8 GB)**;
`published*` = transcribed from the paper (we implemented both but our reduced budget /
a checkpoint bug would misrepresent them, see [caveats](#-caveats--honesty-notes)).

### MVTec AD — focus dataset

**Bold** = best *measured* value within its group.

| Method | Source | Img AUROC | Pix AUROC | AU-PRO | **pAP** | SegF1 |
|---|---|:--:|:--:|:--:|:--:|:--:|
| *Group A — training sees no real anomalies* | | | | | | |
| KAIST Dual-KD | ours | 89.58 | 88.40 | 64.47 | 20.72 | 28.75 |
| **KAIST + pAP proxy (C1)** | ours | **90.31** | **90.20** | **69.22** | **26.31** | **34.19** |
| PA-CLIP (0-shot) | ours | 62.36 | 74.03 | 48.82 | 6.91 | 13.27 |
| GCAFlow* | published | 99.7 | 98.4 | — | — | — |
| UniAS* | published | — | 98.22 | — | 65.12 | 59.33 |
| *Group B — few-shot: 4 normal + 4 real anomalous (masks)* | | | | | | |
| **MadCLIP (4-shot)** | ours | **95.05** | **95.97** | **89.85** | **58.88** | **58.54** |
| MADPOT (4-shot) | ours | 84.82 | 87.27 | 75.53 | 50.56 | 49.73 |

> Inside Group A (like-for-like), the pAP proxy makes **C1 the best measured method on all five
> quality metrics**. The published rows have the highest pixel AUROC (98.2–98.4) — yet GCAFlow
> reports *no* pAP/PRO/DSC at all, and UniAS's 98.22 pixel AUROC corresponds to only 65.12 pAP:
> the exact saturation gap this project is about.

### VisA & BTAD

<details>
<summary><b>VisA (12 categories)</b> — click to expand</summary>

| Method | Source | Img AUROC | Pix AUROC | AU-PRO | **pAP** | SegF1 |
|---|---|:--:|:--:|:--:|:--:|:--:|
| KAIST Dual-KD | ours | 81.53 | 90.12 | 64.62 | 8.68 | 13.39 |
| **KAIST + pAP proxy (C1)** | ours | **82.33** | **92.44** | **71.43** | **13.01** | **18.94** |
| PA-CLIP (0-shot) | ours | 64.02 | 74.60 | 33.19 | 2.26 | 5.04 |
| GCAFlow* | published | 98.2 | 99.0 | — | — | — |
| UniAS* | published | — | 97.80 | — | 40.06 | 32.50 |
| **MadCLIP (4-shot)** | ours | 85.33 | **93.53** | **81.95** | **29.05** | **34.47** |
| MADPOT (4-shot) | ours | **85.70** | 72.99 | 54.08 | 20.71 | 22.32 |

</details>

<details>
<summary><b>BTAD (3 categories)</b> — click to expand</summary>

| Method | Source | Img AUROC | Pix AUROC | AU-PRO | **pAP** | SegF1 |
|---|---|:--:|:--:|:--:|:--:|:--:|
| KAIST Dual-KD | ours | 91.75 | 85.76 | 44.24 | 22.44 | 27.33 |
| **KAIST + pAP proxy (C1)** | ours | **91.87** | **88.10** | **47.99** | **32.19** | **40.34** |
| PA-CLIP (0-shot) | ours | 58.03 | 73.56 | 31.12 | 5.01 | 10.34 |
| GCAFlow* | published | 97.3 | 98.0 | — | — | — |
| UniAS* | published | *not evaluated in the paper* | | | | |
| **MadCLIP (4-shot)** | ours | **94.65** | **94.74** | **79.99** | **57.65** | **58.77** |
| MADPOT (4-shot) | ours | 90.55 | 89.77 | 67.88 | 50.36 | 52.13 |

</details>

The **ordering is identical on all three datasets** — in Group A, C1 > KAIST base > PA-CLIP on
every localization metric. This consistency matters more than any single number. **VisA is the
hardest**: pAP roughly halves vs MVTec AD (defects are tiny), and the published numbers show the
same drop (UniAS 65.1 → 40.1).

### Contribution 1 — pAP proxy loss

Baseline vs C1 in the **same run, same budget, same harness** — the one comparison the compute
caveat does not touch.

**Overall (N = 30):**

| Variant | Img AUROC | Pix AUROC | AU-PRO | **pAP** | SegF1 |
|---|:--:|:--:|:--:|:--:|:--:|
| KAIST Dual-KD (baseline) | 86.58 | 88.82 | 62.51 | 16.08 | 22.46 |
| **+ pAP proxy (C1)** | **87.28** | **90.89** | **67.98** | **21.58** | **28.71** |
| **Δ** | **+0.70** | **+2.07** | **+5.47** | **+5.50** | **+6.25** |

**Δ per dataset** — the proxy improves every localization metric on every dataset:

| Dataset | Δ Img AUROC | Δ Pix AUROC | Δ AU-PRO | Δ pAP | Δ SegF1 |
|---|:--:|:--:|:--:|:--:|:--:|
| MVTec AD | +0.73 | +1.80 | +4.75 | **+5.59** | +5.44 |
| VisA | +0.80 | +2.32 | +6.81 | **+4.33** | +5.55 |
| BTAD | +0.12 | +2.34 | +3.75 | **+9.75** | +13.01 |

<div align="center">
<img src="outputs/phase2_contributions.png" width="80%" alt="Contribution 1 improvements across localization metrics"/>
</div>

> **No trade-off:** image-level detection goes *up* slightly while every localization metric
> improves. Training directly for the metric that matters works.

### Contribution 2 — VIB (negative result)

A Variational Information Bottleneck on the KD student — intended to block the identity shortcut —
made localization **much worse** (overall AU-PRO −23.6, pAP −9.2, pixel AUROC −13.1; image AUROC
roughly unchanged). The bottleneck discards exactly the fine spatial information localization
needs, and β cannot be tuned without breaking the no-test-tuning rule. Reported openly as
informative for future work — motivating the gentler alternative (test-time BN adaptation, left as future work).

### Medical→industrial transfer

Overall means (N = 30), 4-shot protocol:

| Method | Img AUROC | Pix AUROC | AU-PRO | **pAP** | SegF1 |
|---|:--:|:--:|:--:|:--:|:--:|
| **MadCLIP** | 91.12 | 94.87 | 85.70 | **46.82** | 48.94 |
| MADPOT | 85.75 | 81.81 | 66.19 | 38.60 | 39.01 |

MadCLIP gives **the best localization measured anywhere in the project** — but Group B is *not*
like-for-like with Group A. MadCLIP's +32.6 pAP over C1 on MVTec AD is what **4 real defect
examples with masks** buy on top of a strong CLIP prior. Both lab methods transfer from the
medical to the industrial domain without modification, and run ~5× faster than KAIST on our GPU.

---

## 🗂 Repository structure

```
CV_DL_Project/
├── src/
│   ├── data/            MVTec AD / VisA / BTAD / MVTec AD 2 loaders + augmentation
│   ├── models/
│   │   ├── kaist_dual_kd/   dual heterogeneous students + Noisy-OR fusion
│   │   ├── gca_flow/        H-Flow blocks + Global Channel Attention
│   │   ├── uni_as/          transformer decoder + MGG-CNN
│   │   └── pa_clip/         CLIP dual memory bank (PAD scoring)
│   ├── losses/
│   │   ├── pap_proxy.py     ⭐ differentiable pAP proxy loss (Contribution 1)
│   │   ├── vib.py           VIB regularization (Contribution 2)
│   │   └── distillation.py  KD losses + Noisy-OR
│   ├── metrics/evaluation.py   unified six-metric harness
│   ├── training/           trainer + test-time BN adaptation
│   └── utils/visualization.py
├── scripts/             run_full_eval.py, run_pap.py
├── third_party/         UniAS (official), MadCLIP, MADPOT
├── results/             evaluation JSON / CSV / logs (heavy checkpoints excluded)
├── outputs/             all report figures (PNG)
├── notebooks/           00–08 end-to-end notebooks
├── papers/              14-paper reference corpus + text extracts
└── requirements.txt
```

### Key result files

| File | Contents |
|---|---|
| [`results/01_06_results.json`](results/01_06_results.json) | KAIST Dual-KD, GCAFlow, UniAS, PA-CLIP, C1 — 30 categories |
| [`results/repro_eval_2026-06-08.json`](results/repro_eval_2026-06-08.json) | PA-CLIP, MadCLIP, MADPOT — corrected harness |
| [`results/published_reference.json`](results/published_reference.json) | GCAFlow / UniAS cited figures (with provenance notes) |
| [`results/SUMMARY_means_2026-05-21.txt`](results/SUMMARY_means_2026-05-21.txt) | per-method means, earlier full run |

---

## 🔁 Reproducing

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python verify_gpu.py                      # confirm CUDA

# 2. Datasets — place under datasets/ as expected by the loaders in src/data/
#    datasets/mvtec-ad/  datasets/VisA_anomaly_detection/  datasets/BTAD/

# 3. Full Phase-1 evaluation (all methods, all datasets, six metrics)
python scripts/run_full_eval.py

# 4. Contribution 1 — pAP proxy fine-tune + evaluation
python scripts/run_pap.py
```

The `00`–`08` notebooks walk through setup, the evaluation harness, each method, the
cross-paradigm comparison, and the contributions.

> **Datasets and model checkpoints are not committed.** Download the public benchmarks and
> place them under `datasets/` following the paths in `src/data/`.

---

## ⚠️ Caveats & honesty notes

This project deliberately reports what it actually measured and marks the rest.

- **Compute budget.** All measured runs use a single **RTX 4060 Laptop (8 GB)**. KAIST Dual-KD
  follows the paper pipeline but trains for **500 iterations/category — 1/10 of the paper's
  5,000**. Our MVTec image-AUROC mean (89.58) is below the published 99.7 for this reason, not
  because of a method flaw — we already reach paper-level AUROC on 6/15 categories (leather 100.0,
  tile 99.75, carpet 98.9, bottle 98.8, zipper 98.7, grid 98.5).
- **GCAFlow & UniAS are cited, not measured.** Both were implemented and trained, but (i) the
  reduced budget hurt flow-based density estimation, and (ii) a checkpoint-saving bug dropped
  BatchNorm running statistics, so reloaded models degrade. Publishing numbers far below the
  methods' real capability would mislead — we cite the papers and say so.
- **The C1 comparison is fully fair.** Baseline and C1 share code, budget, harness, and run — the
  one comparison the budget caveat does not touch.
- **AU-PRO harness.** The final harness sweeps *quantile* thresholds (scale-invariant); an earlier
  linear-threshold version under-reported AU-PRO for skewed maps by ≤ 3.5 pts and changes no
  conclusion. Zero-/few-shot rows all use the corrected version.
- **No test-set hyperparameter tuning.** All hyperparameters were fixed before evaluation.

---

## 📚 Reference corpus

Method papers referenced: KAIST Dual-KD (2509.24448), GCAFlow (Sensors 2025), UniAS (2501.12295),
PA-CLIP (2503.01292), MadCLIP (2506.23810), MADPOT (2507.06733); plus PatchCore, and the pAP /
AP-Loss line (Chen et al., CVPR 2019). Benchmarks: MVTec AD (CVPR 2019), VisA (ECCV 2022),
BTAD (ISIE 2021).

## 📝 Citation

```bibtex
@misc{tabsho2026iad,
  author = {Tabsho, Ahmad},
  title  = {Industrial Visual Anomaly Detection: Comparing Paradigms Under One Protocol,
            a Differentiable pAP Loss, and a Medical-to-Industrial Few-Shot Transfer Study},
  school = {University of Verona, Dept. Engineering for Innovation Medicine},
  year   = {2026},
  note   = {CV \& DL course project, AY 2025--2026}
}
```

## License

Released under the [MIT License](LICENSE). Third-party code under `third_party/` retains its
original license. Dataset licenses belong to their respective owners.

<div align="center">
<sub>University of Verona · Dept. Engineering for Innovation Medicine · AY 2025–2026</sub>
</div>
