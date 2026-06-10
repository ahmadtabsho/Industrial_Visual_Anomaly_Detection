"""Builds 10_reproduce_from_saved.ipynb — the load-from-saved reproduction notebook."""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(ROOT, '10_reproduce_from_saved.ipynb')


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": list(_split(lines))}


def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": list(_split(lines))}


def _split(lines):
    text = "\n".join(lines)
    out = text.split("\n")
    return [l + "\n" for l in out[:-1]] + [out[-1]]


cells = [
    md(
        "# Reproduce All Methods from Saved Models — Corrected Metrics",
        "",
        "This notebook **loads the saved checkpoints** for every method and re-evaluates",
        "them under a corrected, sensible metric set. No training happens here",
        "(PA-CLIP is zero-shot and rebuilds its memory bank at test time by design).",
        "",
        "## Two harness problems this run fixes",
        "1. **AU-PRO was broken.** It swept thresholds *linearly* between score min/max, so for",
        "   skewed/saturated score maps almost every threshold landed in empty score space and",
        "   the curve collapsed to ~0 even for a perfect detector (MADPOT hit 0.6 mean; MadCLIP/",
        "   GCAFlow were badly depressed). AU-PRO must be invariant to monotonic rescaling — it is",
        "   now computed with a **quantile threshold sweep**, anchored at FPR=0 and interpolated",
        "   to exactly max_fpr=0.3.",
        "2. **DSC == SegF1.** Dice on a binary mask *is* the F1 score; the two columns were",
        "   identical in all 210 entries. **DSC is dropped.**",
        "",
        "## Metric set reported here",
        "`image_auroc`, `pixel_auroc`, `pap`, `au_pro` (fixed), `seg_f1`, `throughput`.",
        "All are computed by the shared harness `src/metrics/evaluation.py`.",
        "",
        "## Reproducibility of each method from its saved checkpoint",
        "| Method | Checkpoint source | Reproduces? |",
        "|---|---|---|",
        "| KAIST Dual-KD | `results/kaist/` (17/30 saved) | **exact** (13 MVTec cats have no ckpt → null) |",
        "| KAIST+pAP (C1) | `results/kaist_c1/` (30/30) | **exact** |",
        "| PA-CLIP | zero-shot (no ckpt) | ~ (stochastic coreset) |",
        "| MadCLIP | `third_party/MadCLIP-main/ckpt/` (30/30) | **exact** |",
        "| MADPOT | `third_party/MADPOT-main/ckpt/` (30/30) | **exact** |",
        "| GCAFlow | `results/gcaflow/` | **NOT reproducible** — ckpt dropped BN buffers |",
        "| UniAS | `results/unias/` | **NOT reproducible** — ckpt dropped BN buffers |",
        "",
        "GCAFlow & UniAS `save_trainable()` persisted only `requires_grad` params and dropped all",
        "buffers (BatchNorm running stats of trainable layers). They evaluated fine originally",
        "(in-memory, right after training) but cannot be reloaded faithfully. For these two we show",
        "**published paper figures** (`results/published_reference.json`), clearly flagged.",
    ),
    md("## 0 · Config"),
    code(
        "import os, sys, json, subprocess",
        "import numpy as np, pandas as pd",
        "",
        "ROOT = '/home/tab/Desktop/VeronaUniversity/CV_DL_Project'",
        "os.chdir(ROOT); sys.path.insert(0, ROOT)",
        "PY  = sys.executable",
        "OUT = os.path.join(ROOT, 'results', 'repro_eval_2026-06-08.json')",
        "PUB = os.path.join(ROOT, 'results', 'published_reference.json')",
        "METRICS = ['image_auroc', 'pixel_auroc', 'pap', 'au_pro', 'seg_f1', 'throughput']",
        "",
        "# Set True to (re)run the GPU reproduction from scratch (~1-2 h on an RTX 4060).",
        "# False = just load the already-produced results JSON and display the tables.",
        "RUN_REPRO = False",
        "",
        "print('python :', PY)",
        "print('results:', OUT)",
        "print('exists :', os.path.exists(OUT))",
    ),
    md(
        "## 1 · Reproduce from saved checkpoints",
        "",
        "Each method group runs in its **own subprocess**. This is required: MadCLIP and MADPOT",
        "ship packages with identical names (`CLIP`, `Prompt`, `dataset`, `utils`, `loss`) and",
        "each `os.chdir`s into its own repo, so they cannot share a Python process with each",
        "other or with the `src/` methods. All three groups merge into the same results JSON.",
    ),
    code(
        "def run_group(args):",
        "    cmd = [PY, '-u', 'scripts/repro_eval.py'] + args",
        "    print('RUN', ' '.join(repr(a) if ' ' in a else a for a in cmd))",
        "    subprocess.run(cmd, check=True)",
        "",
        "# Group A: the faithfully-loadable src/ methods (KAIST 17/30, C1 30/30, PA-CLIP zero-shot)",
        "if RUN_REPRO:",
        "    run_group(['--group', 'main4',",
        "               '--methods', 'KAIST Dual-KD', 'KAIST+pAP (C1)', 'PA-CLIP',",
        "               '--out', OUT])",
        "else:",
        "    print('RUN_REPRO=False -> skipping; using existing results JSON')",
    ),
    code(
        "# Group B: MadCLIP (loads third_party/MadCLIP-main/ckpt/<cat>.pth)",
        "if RUN_REPRO:",
        "    run_group(['--group', 'madclip', '--out', OUT])",
        "else:",
        "    print('skipped')",
    ),
    code(
        "# Group C: MADPOT (loads third_party/MADPOT-main/ckpt/<cat>.pth)",
        "if RUN_REPRO:",
        "    run_group(['--group', 'madpot', '--out', OUT])",
        "else:",
        "    print('skipped')",
    ),
    md("## 2 · Load results into a tidy table"),
    code(
        "results = json.load(open(OUT))",
        "pub     = json.load(open(PUB))",
        "",
        "rows = []",
        "for method, dss in results.items():",
        "    for ds, cats in dss.items():",
        "        for cat, m in cats.items():",
        "            if m is None:      # missing checkpoint (e.g. 13 KAIST MVTec categories)",
        "                continue",
        "            rows.append(dict(method=method, dataset=ds, category=cat,",
        "                             **{k: m.get(k) for k in METRICS}))",
        "df = pd.DataFrame(rows)",
        "print('reproduced category-rows:', len(df))",
        "print('methods reproduced     :', sorted(df.method.unique()))",
        "",
        "# coverage: how many categories were reproduced per method/dataset",
        "cov = df.groupby(['method', 'dataset']).size().unstack(fill_value=0)",
        "cov",
    ),
    md("## 3 · Per-dataset means (corrected metrics)"),
    code(
        "means = df.groupby(['method', 'dataset'])[METRICS].mean().round(2)",
        "means",
    ),
    md("### Per-metric comparison (method × dataset)"),
    code(
        "from IPython.display import display",
        "for metric in ['image_auroc', 'pixel_auroc', 'pap', 'au_pro', 'seg_f1']:",
        "    print('=' * 60, '\\n', metric)",
        "    piv = df.pivot_table(index='method', columns='dataset',",
        "                         values=metric, aggfunc='mean').round(2)",
        "    display(piv)",
    ),
    md("### Overall mean per method (across all reproduced categories)"),
    code(
        "overall = (df.groupby('method')[METRICS].mean().round(2)",
        "             .sort_values('pap', ascending=False))",
        "overall",
    ),
    md(
        "## 4 · Published reference — GCAFlow / UniAS (NOT reproduced)",
        "",
        "These checkpoints are lossy (BatchNorm buffers were never saved). Only the headline",
        "figures reported in the source papers are available; there is no per-category grid.",
    ),
    code(
        "for meth, info in pub.items():",
        "    if meth.startswith('_'):",
        "        continue",
        "    print(f\"{meth}  [{info['source']}]\")",
        "    print(f\"   reproducible_from_ckpt = {info['reproducible_from_ckpt']}\")",
        "    print(f\"   reason: {info['reason']}\")",
        "    for ds, mt in info['published'].items():",
        "        print('   published:', ds, mt)",
        "    print()",
    ),
    md("## 5 · Save a tidy CSV of the reproduced results"),
    code(
        "csv_path = OUT.replace('.json', '_tidy.csv')",
        "df.to_csv(csv_path, index=False)",
        "print('wrote', csv_path)",
    ),
    md(
        "## Notes & caveats",
        "",
        "- **AU-PRO values changed vs the old JSON** — the old ones were produced by the broken",
        "  linear-sweep implementation. The new values are the trustworthy ones. `image_auroc`,",
        "  `pixel_auroc`, `pap` are ranking-based and were never affected (they match the old run",
        "  exactly for the bit-exact methods).",
        "- **SegF1 uses an F1-optimal threshold fit on the test masks** (an oracle/'best-F1'",
        "  operating point). Standard for AD papers, but it is not a deployable threshold.",
        "- **MadCLIP / MADPOT are few-shot, mask-supervised** (k=4 abnormal images *with* GT masks",
        "  at train time). This is a different protocol from the one-class unsupervised methods",
        "  (KAIST, GCAFlow, UniAS) — their higher pixel scores reflect that supervision and are not",
        "  apples-to-apples. The 4 support images are excluded from each test set (no leakage).",
        "- **PA-CLIP is zero-shot** and builds its memory bank with a stochastic coreset, so its",
        "  numbers vary slightly run-to-run.",
        "- **KAIST Dual-KD base** has 13 MVTec categories with no saved checkpoint → null. The",
        "  KAIST+pAP (C1) variant is complete (30/30).",
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(NB_PATH, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", NB_PATH, "with", len(cells), "cells")
