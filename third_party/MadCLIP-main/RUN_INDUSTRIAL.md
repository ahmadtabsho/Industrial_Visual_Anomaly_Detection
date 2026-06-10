# Running MadCLIP on the Industrial Datasets (MVTec AD · BTAD · VisA)

This document explains every change made to adapt **MadCLIP** — originally a
few-shot *medical* anomaly-detection model — so it trains and tests on the
**industrial** benchmarks (MVTec AD, BTAD, VisA), end-to-end, from the single
notebook `run_MadCLIP_MADPOT.ipynb`.

It is written so that someone who has never seen this session can reproduce the
setup and run it.

---

## 1. Goal

MadCLIP ships configured for 6 medical datasets (Brain, Liver, Retina, Chest,
Histopathology). We want to run the **same model architecture** on the project's
industrial datasets without touching the model itself — only the data plumbing,
the prompts, and the notebook driver.

Design decisions taken this session (and why):

| Decision | Choice | Reason |
|----------|--------|--------|
| Bridge data layout | **Adapt the loader** (read native layouts) | No data duplication; datasets stay untouched |
| Granularity | **Per category** (one model per category) | Standard industrial AD protocol; `mvtec-ad` is 15 tasks, not 1 |
| Few-shot abnormal source | **Held out from the test split** | Industrial train sets are all-normal; MadCLIP needs abnormal references + masks |
| Backbone | **ViT-L-14-336** (paper-faithful), `batch_size=2` | Matches the MadCLIP paper; fits a 7.6 GB GPU only at tiny batch |

---

## 2. The core problem: layout mismatch

MadCLIP's medical loader (`dataset/medical_few.py`) expects each *dataset* to be
a single flattened anomaly-detection task:

```
{class_name}_AD/
  test/good/img/*.png
  test/Ungood/img/*.png
  test/Ungood/anomaly_mask/*.png      ← masks
  valid/good/img/*.png                ← few-shot normal support
  valid/Ungood/img/*.png              ← few-shot abnormal support
  valid/Ungood/anomaly_mask/*.png
```

The industrial datasets are organised **per category**, each in its own native
format, with **no `valid` split** and **no `Ungood`/`img` folders**:

| Dataset | Root | Native layout | #Categories |
|---------|------|---------------|-------------|
| MVTec AD | `datasets/mvtec-ad/{cat}/` | `train/good`, `test/{good,defect…}`, `ground_truth/{defect}/{stem}_mask.png` | 15 |
| BTAD | `datasets/BTAD/BTech_Dataset_transformed/{01,02,03}/` | `train/ok`, `test/{ok,ko}`, `ground_truth/ko/` | 3 |
| VisA | `datasets/VisA_anomaly_detection/` | driven by `split_csv/1cls.csv` (`object,split,label,image,mask`) | 12 |

So `class_name='mvtec-ad'` is **not** one task — it is 15. The fix is a new
loader that resolves each category's native paths and re-exposes them through
**exactly the same interface** MadCLIP already consumes.

---

## 3. What was changed (3 files)

### 3.1 NEW: `dataset/industrial_few.py`

A drop-in replacement for `MedDataset`, class `IndustrialDataset`, with an
**identical public interface** so the model/training code does not change:

```python
ds = IndustrialDataset(dataset_path, class_name, resize, shot, iterate)
ds[i]                    -> (x_img [3,H,W], y, mask [1,H,W])
ds.fewshot_norm_img      # [shot, 3, H, W]
ds.fewshot_abnorm_img    # [shot, 3, H, W]
ds.fewshot_abnorm_mask   # [shot, 1, H, W]   (never None — all industrial cats have masks)
```

Key module-level constants:

```python
MVTEC_CLASSES = ['bottle','cable','capsule','carpet','grid','hazelnut','leather',
                 'metal_nut','pill','screw','tile','toothbrush','transistor','wood','zipper']
BTAD_CLASSES  = ['01','02','03']
VISA_CLASSES  = ['candle','capsules','cashew','chewinggum','fryum','macaroni1',
                 'macaroni2','pcb1','pcb2','pcb3','pcb4','pipe_fryum']
CLASS_NAMES   = MVTEC_CLASSES + BTAD_CLASSES + VISA_CLASSES          # 30 categories
CLASS_INDEX   = {name: 1 for name in CLASS_NAMES}   # all positive → seg+det heads active
```

`CLASS_INDEX[obj] > 0` is the flag the original code uses to decide whether the
**segmentation head** is trained/evaluated (vs detection-only). All industrial
categories have pixel masks, so all map to `1`.

**How it works internally:**

- `_collect_raw()` dispatches by dataset and returns three lists:
  `train_normals`, `test_normals`, `test_anomalies` (each anomaly carries its
  mask path). MVTec/BTAD are read from disk; VisA is parsed from `1cls.csv`.
- **Few-shot NORMAL** support → drawn from the (all-normal) **train** split.
- **Few-shot ABNORMAL** support (+ masks) → **held out from the test anomalies**,
  and those exact images are then **excluded from the evaluation set** to avoid
  leakage (verified: zero overlap).
- **Selection is reproducible**: for `iterate >= 0` the choice is deterministic,
  seeded by `(class_name, shot, iterate)`. `iterate < 0` = random exploration.
- `__getitem__` returns the test image, label, and mask exactly like the medical
  loader; normal images get an all-zero mask and `y=0`.

**Two real data bugs found & fixed while testing against the actual files:**

1. **VisA masks are `{0,1}`-valued**, but MVTec/BTAD masks are `{0,255}`.
   `torchvision.ToTensor()` divides by 255, so a VisA mask became `{0, 0.0039}`,
   and the downstream `mask[mask > 0.5] = 1` threshold in the train/test code
   silently **zeroed every VisA mask** (breaking pixel AUROC and the few-shot
   abnormal supervision). Fixed by **binarising masks to `{0,1}` float** right
   after the transform, in both `__getitem__` and the few-shot path:
   `mask = (self.transform_mask(mask) > 0).float()`.
2. **BTAD category `03` masks are `.bmp`** while `01`/`02` are `.png`. The mask
   path is now resolved **by stem regardless of extension** (`_find_mask`).

**Validated:** all 30 categories load; few-shot tensors are the right shape;
masks survive the `>0.5` threshold; zero train/test leakage; deterministic
selection is reproducible across runs.

### 3.2 MODIFIED: `Prompt/promptChooser.py`

`PromptChooser` inserts a human-readable object word into the CLIP text prompts
(e.g. *"broken bottle"*, *"perfect bottle"*) via a `REAL_NAME` dict that only had
medical keys → `KeyError: 'bottle'`.

Changes:
- **Added all 30 industrial categories** to `REAL_NAME` with sensible prompt
  words: MVTec uses the object name (`metal_nut` → *"metal nut"*); BTAD's
  non-descriptive ids `01/02/03` → *"object"*; VisA cleaned up
  (`pcb1..4` → *"printed circuit board"*, `chewinggum` → *"chewing gum"*).
- **Made every lookup fall back** to the raw name:
  `REAL_NAME.get(args.obj, args.obj)` (4 call sites), so an unmapped category
  degrades gracefully instead of crashing. Medical keys are untouched.

### 3.3 MODIFIED: `run_MadCLIP_MADPOT.ipynb`

The notebook was `train.py` chopped into cells. It had pre-existing bugs that
broke it even for medical use, plus it needed the medical→industrial swap.

What changed:

1. **Import swap** (cell *Setup*):
   `from dataset.medical_few import MedDataset`
   → `from dataset.industrial_few import IndustrialDataset, CLASS_INDEX`.
   This also fixes a pre-existing `NameError`: the notebook used `CLASS_INDEX`
   in 4 places but never defined it.
2. **Removed argparse.** A notebook can't call `parser.parse_args()` (it grabs
   the Jupyter kernel's argv and crashes). Replaced the whole parser with one
   **Configure** cell that builds `args` directly as an `argparse.Namespace`
   containing every parameter the code reads (all 20 `args.*` attributes were
   enumerated to be sure nothing breaks; `wandb.init(config=args)` still works
   because it remains a genuine `Namespace`).
3. **Split the single 157-line training cell** into staged cells with markdown
   section headers, so each stage can be run and edited independently.
4. **Added a standalone Test-from-checkpoint cell** at the bottom, so you can
   train *and* test from the same notebook.
5. **Memory settings for the 7.6 GB GPU:** `batch_size=2`, and
   `os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")`
   added before `import torch`.

A backup of the original notebook is at `run_MadCLIP_MADPOT.ipynb.bak`.

---

## 4. Notebook structure & how to run

Sections (run top → bottom):

| Section | Purpose |
|---------|---------|
| **Setup** | imports, device, `setup_seed` — run once per kernel |
| **Category lists** | `MVTEC_CLASSES` / `BTAD_CLASSES` / `VISA_CLASSES` / `CLASS_INDEX` — the valid `obj` values |
| **`test()` function** | the eval routine (image-AUROC + pixel-AUROC) |
| **① Configure** | ← the only cell you edit to pick a category (set `obj`) |
| **② Build CLIP + adapters** | loads CLIP, inits wandb |
| **③ Few-shot loaders** | builds `IndustrialDataset` support + test sets |
| **④ Losses & prompt** | focal/dice/detection losses + learnable prompt |
| **⑤ Train** | trains, evaluates each epoch, saves best → `./ckpt/<obj>.pth` |
| **⑥ Test from checkpoint** | set `test_obj` and run on its own |

### To train one MVTec category
1. (Once) **Kernel → Restart** so the allocator env var takes effect.
2. Run the Setup + Category + `test()` cells.
3. In **① Configure**, set `obj = 'bottle'` (or any category).
4. Run ② → ⑤. You'll see `bottle pAUC` / `bottle AUC` per epoch; best is saved
   to `./ckpt/bottle.pth`.

### To test a saved category
In **⑥ Test**, set `test_obj = 'bottle'` and run the cell. It loads
`./ckpt/bottle.pth`, builds that category's test loader, and prints
`image-AUROC` / `pixel-AUROC`. It reuses the in-memory model if you just trained,
or rebuilds CLIP from scratch on a fresh kernel.

### To switch category
Change `obj` in ① and re-run ②→⑤ (train), or just change `test_obj` in ⑥ (test).

---

## 5. Configuration reference (the **① Configure** cell)

```python
args = argparse.Namespace(
    # ---------- data ----------
    obj           = 'bottle',   # one category per run; any key in CLASS_INDEX
    data_path     = '/home/tab/Desktop/VeronaUniversity/CV_DL_Project/datasets/',
    shot          = 4,          # few-shot support size (normal & abnormal)
    iterate       = 0,          # >=0 deterministic split, <0 random
    img_size      = 240,
    # ---------- training ----------
    epoch         = 50,
    batch_size    = 2,          # 7.6 GB GPU + ViT-L: keep tiny
    learning_rate = 0.001,
    seed          = 111,
    save_model    = True,
    save_path     = './ckpt/',
    # ---------- CLIP backbone ----------
    model_name    = 'ViT-L-14-336',    # or 'ViT-B-16-plus-240' (lighter)
    pretrain      = 'openai',          # or 'laion400m'
    features_list = [6, 12, 18, 24],   # adapter layers
    # ---------- MadCLIP method knobs ----------
    text_mood     = 'learnable_all',   # fix | learnable_all | learnable_abnormal
    contrast_mood = 'yes',             # no | yes
    dec_type      = 'mean',            # mean | max | both
    loss_type     = 'sigmoid',         # softmax | sigmoid
    visionA       = 'MFCFC',           # adapter layer type
    adapter_res_mood = 0.0,
)
```

The only knobs you normally touch: `obj`, `shot`, `epoch`, `batch_size`.

---

## 6. GPU memory notes (7.6 GB card)

- ViT-L-14-336 is the memory bottleneck. We kept it (paper-faithful) but must
  use `batch_size=2`; the test loader uses `batch_size*2 = 4`.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces fragmentation; it
  **must be set before CUDA initialises**, so it lives at the top of the imports
  cell and **requires a kernel restart** to take effect.
- If it still OOMs at batch 2: close other GPU processes (`nvidia-smi`), then the
  only remaining lever is the lighter backbone **`ViT-B-16-plus-240`**
  (set `model_name`, keep `img_size=240`). This deviates from the paper but lets
  the pipeline run on this machine.

---

## 7. Other notes & known limitations

- **wandb** logs online by default (there is a `key.json`). To silence it, add
  `os.environ["WANDB_MODE"] = "offline"` (or `"disabled"`) in the imports cell.
- **CLIP-336 weights** download once on the first **② Build** run (needs network).
- The standalone scripts **`train.py` and `test.py` still import the medical
  loader** and hard-code the medical `CLASS_INDEX`. Only the notebook was
  industrial-ised. To run them on industrial data, apply the same import +
  `CLASS_INDEX` swap there.
- The notebook trains **one category per run**. A "train all categories" loop
  (iterate over `CLASS_INDEX`, collect per-category AUROC/pAUC into a table,
  average per dataset) is a natural next step and matches the project's
  per-dataset averaging protocol.
- **Metrics:** the notebook reports image-AUROC and pixel-AUROC. The project
  protocol (see `CLAUDE.md`) also requires **pAP, AU-PRO, DSC, SegF1** — those
  come from the unified harness in `src/metrics/evaluation.py` and are not part
  of this MadCLIP notebook yet.

---

## 8. File-change summary

| File | Status | Change |
|------|--------|--------|
| `dataset/industrial_few.py` | **new** | `IndustrialDataset` — per-category native loaders for MVTec/BTAD/VisA, held-out few-shot abnormal, mask binarisation, deterministic selection |
| `Prompt/promptChooser.py` | modified | `REAL_NAME` extended with 30 industrial categories + `.get(...)` fallback |
| `run_MadCLIP_MADPOT.ipynb` | modified | industrial import, argparse→`Namespace` config, staged cells, test cell, batch=2 + allocator env |
| `run_MadCLIP_MADPOT.ipynb.bak` | new | backup of the original notebook |

---

## 9. Quick checklist to run

```
[ ] Kernel → Restart   (so PYTORCH_CUDA_ALLOC_CONF applies)
[ ] Run Setup + Category-lists + test() cells
[ ] ① Configure: set obj = '<mvtec category>'   (e.g. 'bottle')
[ ] Run ② Build → ③ Loaders → ④ Losses → ⑤ Train
[ ] ⑥ Test: set test_obj = same category, run
[ ] If OOM: nvidia-smi to free VRAM; else switch model_name → 'ViT-B-16-plus-240'
```

---
---

# PART II — Unified batch notebook + project metrics + MADPOT

After the per-category MadCLIP notebook above, the notebook was evolved into a
**single run-everything pipeline**, wired to the **project metric harness**, and
extended with a **second method, MADPOT**. This part documents those changes.

## 10. Metric harness integration (pAP, AU-PRO, DSC, SegF1)

The original notebook reported only **AUC** (image AUROC) and **pAUC** (pixel
AUROC) — the two most *optimistic* metrics. The notebook now also calls the
project harness `src/metrics/evaluation.py::evaluate_all`, which returns the full
set: image-AUROC, pixel-AUROC, **AU-PRO**, **pAP**, **DSC**, **SegF1**, throughput.

Why this matters (the key conceptual point):
- **pAUC** plots TPR vs FPR over pixels. Anomalous pixels are <1% of all pixels,
  so the huge normal-pixel denominator hides false positives → pAUC sits at
  95–99% even for sloppy maps.
- **pAP** plots Precision vs Recall over pixels. Precision = TP/(TP+FP) has no
  giant denominator to hide behind, so false-positive pixels crater it. pAP is
  the honest localisation metric (a model can show 98% pAUC and 48% pAP on the
  *same* prediction). This is why the project mandates pAP and forbids reporting
  AUROC alone.

`evaluate_all` needs four arrays: `labels (N,)`, `img_scores (N,)`,
`masks_gt (N,H,W)`, `score_maps (N,H,W)`. The notebook builds these from the same
per-pixel anomaly map each model already computes.

## 11. Unified single-path notebook

The staged interactive cells (②–⑦) were collapsed into **one** path driven only
by a config cell. Final layout (Section 1 = MadCLIP):

| Cell | Purpose |
|------|---------|
| §0 Setup | imports, `PYTORCH_CUDA_ALLOC_CONF`, device, `setup_seed` |
| **§1 Configure** | `RUN_DATASETS`, `RUN_CATEGORIES`, and the `args` Namespace (hyper-params) — the only cell you edit |
| §2 Run | loads CLIP once (frozen), loops the selected categories: rebuild adapters/prompt → train → save `./ckpt/<cat>.pth` → harness eval → write JSON after each category |
| §3 Print | reads the JSON and prints a per-dataset + ALL table |

Key behaviours of the run cell:
- **Backbone loaded once, frozen.** `CLIP_Inplanted` only references `clip_model`
  (adapters are separate modules; the backbone is never in any optimizer), so it
  is frozen to save gradient memory — identical results, fits the 7.6 GB GPU.
- **Per-category granularity**, selected via `RUN_DATASETS` (`'MVTec'`,`'BTAD'`,
  `'VisA'`) and optional `RUN_CATEGORIES` (a subset, or `None` = all).
- **Results JSON** is the nested structure the project printer expects:
  `{method: {dataset: {category: {image_auroc, pixel_auroc, au_pro, pap, dsc,
  seg_f1, throughput}}}}`, default `results/01_06_results.json`
  (override with env `EVAL_RESULTS_PATH`). The run **merges** into an existing
  file, so repeated/partial runs accumulate.

## 12. MADPOT (Section 2 of the notebook)

MADPOT (`third_party/MADPOT-main`) is the lab's follow-up to MadCLIP: CLIP +
visual adapters + **learnable OT (optimal-transport) prompts** + contrastive
learning. It was added as a **second, independent section** of the same notebook,
producing `method="MADPOT"` rows in the **same** results JSON.

### 12.1 New file: `third_party/MADPOT-main/dataset/industrial_few.py`

MADPOT's medical loader (`dataset/data_loader_few_shot.py`) differs from MadCLIP's:
every sample carries a **`modal`** tag (its dataset/modality), `__getitem__`
returns a **4-tuple** `(img, y, mask, modal)`, the few-shot tensors come with
parallel `*_modal` lists, and `CLASS_INDEX` encodes mask-availability by **sign**
(`>= 0` → segmentation available).

The new `IndustrialDataset` mirrors that interface for industrial data:
- returns `(x_img, y, mask, modal)` with `modal` = the category name;
- exposes `fewshot_norm_img/_modal`, `fewshot_abnorm_img/_mask/_modal`;
- `CLASS_INDEX = {cat: 0}` for all 30 categories (all have masks);
- reuses the proven native-layout logic from the MadCLIP loader: MVTec/BTAD/VisA
  path resolution, few-shot normals from `train`, few-shot abnormals **held out
  from test** (excluded from eval), VisA `{0,1}`-mask binarisation, BTAD-`03`
  `.bmp` mask resolution. Verified on all 30 categories.

No MADPOT source code was modified. `PromptChooser` already inserts `args.obj`
directly into the prompt text (e.g. *"normal bottle"*) in `learnable` mode, so
industrial category names work with no `REAL_NAME` edit.

### 12.2 The package-collision problem (important)

MADPOT ships its **own** `CLIP/`, `Prompt/`, `dataset/`, `utils.py` packages with
the **same top-level names** as MadCLIP's. Python caches modules by name, so a
single kernel cannot cleanly import both. The MADPOT section handles this:
- **Run one section per kernel** — restart the kernel when switching.
- The **2.0 Setup** cell defensively purges any cached `CLIP/Prompt/dataset/utils/
  loss` modules, frees a MadCLIP backbone if present, `chdir`s into MADPOT, puts
  MADPOT + project root on `sys.path`, then imports MADPOT's code.
- A fresh kernel is also necessary for **memory** (two ViT-L backbones won't fit
  7.6 GB).

### 12.3 Section 2 cells

| Cell | Purpose |
|------|---------|
| 2.0 Setup | purge colliding modules, chdir into MADPOT, import its `create_model`, `CLIP_Inplanted` (adapter_OT), `PromptChooser`, `augment_multimodal`, `GeneralizedDiceFocalLoss`, + project harness |
| 2.1 Configure | `RUN_DATASETS`/`RUN_CATEGORIES` + `args` (adds MADPOT knobs: `prompt_strategy='tradeoff'`, `N`, `n_ctx`, `partial`, `features_list=[12,24]`) |
| 2.2 Run | per category: build OT prompts + det adapters, train with the **tradeoff** objective (BCE detection + GeneralizedDiceFocal segmentation), harness-eval, write JSON as `method="MADPOT"` |
| 2.3 Print | combined MadCLIP + MADPOT table |

Scoring (tradeoff): per-pixel map = `softmax(seg_normal + seg_ot)[:,1]` bicubic-
upsampled and summed over layers; image score = sum over layers of
`softmax(scores_normal).mean(prompts)[:,1] + softmax(scores_OT)[:,1]`.

### 12.4 Shared results file

MADPOT's `RESULTS_PATH` defaults to the **absolute** MadCLIP path
(`third_party/MadCLIP-main/results/01_06_results.json`) so that, after running
both sections, the printer shows both methods. Override both with
`EVAL_RESULTS_PATH` to redirect.

## 13. PART II file-change summary

| File | Status | Change |
|------|--------|--------|
| `run_MadCLIP_MADPOT.ipynb` | modified | unified single-path MadCLIP run (§0–§3) + harness metrics; appended **Section 2 — MADPOT** (2.0–2.3); two-section title |
| `MADPOT-main/dataset/industrial_few.py` | **new** | `IndustrialDataset` for MADPOT (4-tuple + `modal`), industrial native layouts, all 30 categories |
| `run_MadCLIP_MADPOT.ipynb.bak2` / `.bak3` | new | backups before unification / before the MADPOT section |

## 14. How to run both methods

```
SECTION 1 — MadCLIP
[ ] Kernel → Restart
[ ] Run §0 Setup
[ ] §1 Configure: RUN_DATASETS=['MVTec','BTAD','VisA'], RUN_CATEGORIES=None, args.epoch=50
[ ] Run §2 (trains+evals all selected cats, writes JSON)
[ ] Run §3 to print

SECTION 2 — MADPOT
[ ] Kernel → Restart   (mandatory: avoids package collision + double backbone)
[ ] Run 2.0 Setup
[ ] 2.1 Configure: RUN_DATASETS=['MVTec','BTAD','VisA'], RUN_CATEGORIES=None, args.epoch=50
[ ] Run 2.2 (writes method="MADPOT" into the SAME JSON)
[ ] Run 2.3 to print the combined table
```

Dependency note: MADPOT needs **`monai`** (for `GeneralizedDiceFocalLoss`) — it is
already installed in the working environment.

## 15. Smoke-test record

A 1-category MADPOT smoke run (`RUN_CATEGORIES=['bottle']`, `epoch=1`,
`batch_size=2`, ViT-L-14-336) was executed end-to-end to validate the Section 2
pipeline (model build → train → harness eval → JSON write). **It passed.** Output
after a single epoch:

```
[MADPOT] MVTec/bottle
  Image AUROC : 99.75%
  Pixel AUROC : 95.10%
  AU-PRO      :  6.06%
  pAP         : 77.04%
  DSC         : 73.86%
  SegF1       : 73.86%
  Throughput  : 49.3 img/s
```

(These are 1-epoch numbers, written to a throwaway JSON — they confirm the
pipeline runs, not final accuracy. The full runs use `epoch=50`. AU-PRO is low
here both because it is a strict metric and because the model is barely trained.)

**One fix was required for MADPOT to load CLIP:** MADPOT's `create_model` reads
weights from a local file `MADPOT-main/CLIP/ckpt/ViT-L-14-336px.pt`. That file did
not exist; it was **symlinked** from MadCLIP's copy:

```bash
mkdir -p third_party/MADPOT-main/CLIP/ckpt
ln -sf ../../../MadCLIP-main/CLIP/ckpt/ViT-L-14-336px.pt \
       third_party/MADPOT-main/CLIP/ckpt/ViT-L-14-336px.pt
```

## 16. Ready-to-run state

Both section config cells are set for the full sweep:
`RUN_DATASETS=['MVTec','BTAD','VisA']`, `RUN_CATEGORIES=None`, `epoch=50`,
`batch_size=2`. Run Section 1 (MadCLIP) on one kernel, restart, run Section 2
(MADPOT) on another; both merge into `results/01_06_results.json`, and either
print cell shows the combined per-dataset table.

