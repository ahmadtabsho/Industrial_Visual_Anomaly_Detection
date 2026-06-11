# Industrial Visual Anomaly Detection — CV & DL Courses Project

**Ahmad Tabsho (VR548991) · University of Verona · AY 2025–2026**

A unified comparison of anomaly-detection paradigms (knowledge distillation,
normalizing flows, transformer–CNN hybrid, vision-language zero/few-shot) on
MVTec AD, VisA, and BTAD, plus a differentiable **pAP proxy loss** contribution
and a medical→industrial few-shot transfer study (MadCLIP / MADPOT).

## Structure

```
src/                  importable modules (models, losses, data, unified metrics harness)
scripts/              full-evaluation and reproduction scripts
third_party/          UniAS (official), MadCLIP, MADPOT 
results/              evaluation results (JSON/CSV/TXT; heavy artifacts not included)
outputs/              all figures used in the report
```

## Key result files

- `results/01_06_results.json` — measured KAIST Dual-KD + pAP-proxy (C1) run, 30 categories
- `results/repro_eval_2026-06-08.json` — PA-CLIP / MadCLIP / MADPOT, corrected harness
- `results/published_reference.json` — published GCAFlow/UniAS figures (cited, not measured)
- `results/SUMMARY_means_2026-05-21.txt` — per-method means of the earlier full run

Datasets (MVTec AD, VisA, BTAD) and model checkpoints are not included; place
datasets under `datasets/` as described in the loaders in `src/data/`.
