"""
MVTec AD DataLoader
===================
Step 3 — Week 1 of the project plan.

Dataset structure (confirmed from your terminal output):
    mvtec-ad/
        {category}/
            train/
                good/               ← only normal images during training
                    *.png
            test/
                good/               ← normal test images
                    *.png
                {defect_type}/      ← anomalous test images (multiple types)
                    *.png
            ground_truth/
                {defect_type}/      ← pixel-level binary masks
                    {id}_mask.png

Usage:
    from mvtec_dataset import MVTecDataset, get_dataloader, MVTEC_CATEGORIES

    # All categories, test split
    dataset = MVTecDataset(root="datasets/mvtec-ad", split="test")

    # Single category
    dataset = MVTecDataset(root="datasets/mvtec-ad", category="bottle", split="test")

    # DataLoader ready for encoding
    loader = get_dataloader(dataset, batch_size=32)

    for images, labels, masks, meta in loader:
        # images : (B, 3, 224, 224)  float32, normalised
        # labels : (B,)              int  0=normal 1=anomalous
        # masks  : (B, 1, 224, 224)  float32  0/1  (zeros for normal images)
        # meta   : list of dicts {category, defect_type, image_path}
        pass
"""

import os
from pathlib import Path
from typing import Optional, List, Tuple, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import open_clip


# ── All 15 MVTec categories ───────────────────────────────────────────────────
MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

# ── Default CLIP image transforms (224×224, normalised) ───────────────────────
_, _, DEFAULT_TRANSFORM = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai"
)


# =============================================================================
class MVTecDataset(Dataset):
    """
    PyTorch Dataset for MVTec Anomaly Detection.

    Parameters
    ----------
    root       : path to the mvtec-ad/ folder
    category   : one of MVTEC_CATEGORIES, or None to load ALL categories
    split      : "train" or "test"
    transform  : torchvision transform applied to images (default: CLIP 224×224)
    mask_size  : size to resize masks to (should match image size)
    """

    def __init__(
        self,
        root: str,
        category: Optional[str] = None,
        split: str = "test",
        transform=None,
        mask_size: int = 224,
    ):
        assert split in ("train", "test"), "split must be 'train' or 'test'"
        self.root       = Path(root)
        self.split      = split
        self.transform  = transform or DEFAULT_TRANSFORM
        self.mask_size  = mask_size

        # Decide which categories to load
        if category is None:
            cats = MVTEC_CATEGORIES
        else:
            assert category in MVTEC_CATEGORIES, \
                f"Unknown category '{category}'. Choose from:\n{MVTEC_CATEGORIES}"
            cats = [category]

        # Build the sample list
        self.samples: List[Dict] = []
        for cat in cats:
            self._load_category(cat)

        print(f"MVTecDataset | split={split} | categories={cats}")
        print(f"  Total samples : {len(self.samples)}")
        n_normal = sum(1 for s in self.samples if s["label"] == 0)
        n_anom   = sum(1 for s in self.samples if s["label"] == 1)
        print(f"  Normal        : {n_normal}")
        print(f"  Anomalous     : {n_anom}")

    # ── Internal: populate self.samples for one category ──────────────────────
    def _load_category(self, category: str):
        split_dir = self.root / category / self.split

        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split directory not found: {split_dir}\n"
                f"Check your root path and dataset structure."
            )

        for defect_dir in sorted(split_dir.iterdir()):
            if not defect_dir.is_dir():
                continue

            defect_type = defect_dir.name          # "good", "crack", "bent_wire", …
            is_normal   = (defect_type == "good")
            label       = 0 if is_normal else 1

            for img_path in sorted(defect_dir.glob("*.png")):
                # Ground truth mask path (only for anomalous test images)
                if not is_normal and self.split == "test":
                    mask_name = img_path.stem + "_mask.png"
                    mask_path = (
                        self.root / category / "ground_truth" / defect_type / mask_name
                    )
                    mask_path = mask_path if mask_path.exists() else None
                else:
                    mask_path = None

                self.samples.append({
                    "image_path"  : img_path,
                    "mask_path"   : mask_path,
                    "label"       : label,         # 0 = normal, 1 = anomalous
                    "category"    : category,
                    "defect_type" : defect_type,   # "good" for normal samples
                })

    # ── Dataset interface ──────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]

        # ── Load and transform image ───────────────────────────────────────────
        image = Image.open(sample["image_path"]).convert("RGB")
        image = self.transform(image)              # → (3, 224, 224) tensor

        # ── Load mask (or return zeros for normal / train images) ─────────────
        if sample["mask_path"] is not None:
            mask = Image.open(sample["mask_path"]).convert("L")
            mask = mask.resize((self.mask_size, self.mask_size), Image.NEAREST)
            mask = torch.from_numpy(np.array(mask, dtype=np.float32) / 255.0)
            mask = mask.unsqueeze(0)               # → (1, 224, 224)
            mask = (mask > 0.5).float()            # binarise
        else:
            mask = torch.zeros(1, self.mask_size, self.mask_size)

        label = torch.tensor(sample["label"], dtype=torch.long)

        # meta keeps string info that can't go into a default collate batch
        meta = {
            "category"    : sample["category"],
            "defect_type" : sample["defect_type"],
            "image_path"  : str(sample["image_path"]),
        }

        return image, label, mask, meta

    # ── Convenience: filter to a single category ──────────────────────────────
    def filter_category(self, category: str) -> "MVTecDataset":
        """Return a view of this dataset restricted to one category."""
        subset = MVTecDataset.__new__(MVTecDataset)
        subset.root      = self.root
        subset.split     = self.split
        subset.transform = self.transform
        subset.mask_size = self.mask_size
        subset.samples   = [s for s in self.samples if s["category"] == category]
        return subset

    # ── Convenience: get all samples for a category as tensors ────────────────
    def get_few_shot_samples(
        self, category: str, k: int, normal_only: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample K normal + K anomalous images for few-shot training.

        Returns
        -------
        images : (2K, 3, 224, 224)
        labels : (2K,)
        masks  : (2K, 1, 224, 224)
        """
        cat_samples = [s for s in self.samples if s["category"] == category]
        normal  = [s for s in cat_samples if s["label"] == 0]
        anomal  = [s for s in cat_samples if s["label"] == 1]

        rng = np.random.default_rng(seed=42)   # reproducible
        chosen_normal = rng.choice(normal, min(k, len(normal)), replace=False).tolist()
        chosen_anomal = rng.choice(anomal, min(k, len(anomal)), replace=False).tolist()

        chosen = chosen_normal + ([] if normal_only else chosen_anomal)

        images, labels, masks = [], [], []
        for s in chosen:
            img = Image.open(s["image_path"]).convert("RGB")
            img = self.transform(img)
            images.append(img)
            labels.append(torch.tensor(s["label"], dtype=torch.long))

            if s["mask_path"] is not None:
                msk = Image.open(s["mask_path"]).convert("L")
                msk = msk.resize((self.mask_size, self.mask_size), Image.NEAREST)
                msk = torch.from_numpy(np.array(msk, dtype=np.float32) / 255.0)
                msk = (msk.unsqueeze(0) > 0.5).float()
            else:
                msk = torch.zeros(1, self.mask_size, self.mask_size)
            masks.append(msk)

        return torch.stack(images), torch.stack(labels), torch.stack(masks)

    # ── Stats helper ──────────────────────────────────────────────────────────
    def stats(self) -> Dict:
        """Return a summary dict: per-category counts of normal/anomalous."""
        from collections import defaultdict
        result = defaultdict(lambda: {"normal": 0, "anomalous": 0, "defect_types": set()})
        for s in self.samples:
            key = "normal" if s["label"] == 0 else "anomalous"
            result[s["category"]][key] += 1
            if s["label"] == 1:
                result[s["category"]]["defect_types"].add(s["defect_type"])
        return dict(result)


# =============================================================================
def collate_fn(batch):
    """
    Custom collate that handles the meta dict (list of strings).
    Returns: images, labels, masks (all tensors) + list of meta dicts.
    """
    images = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    masks  = torch.stack([b[2] for b in batch])
    meta   = [b[3] for b in batch]
    return images, labels, masks, meta


def get_dataloader(
    dataset: MVTecDataset,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 4,
) -> DataLoader:
    """Convenience wrapper that sets the custom collate_fn."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )


# =============================================================================
# Quick smoke test — run this file directly to verify everything works
# =============================================================================
if __name__ == "__main__":
    import sys

    ROOT = "datasets/mvtec-ad"   # ← adjust if your path differs

    if not Path(ROOT).exists():
        print(f"ERROR: Dataset root not found at '{ROOT}'")
        print("Set ROOT at the bottom of this file to your actual path.")
        sys.exit(1)

    print("=" * 60)
    print("MVTec DataLoader — Smoke Test")
    print("=" * 60)

    # ── Test 1: single category, test split ───────────────────────────────────
    print("\n[Test 1] Single category: bottle, split=test")
    ds = MVTecDataset(root=ROOT, category="bottle", split="test")
    img, lbl, msk, meta = ds[0]
    print(f"  Image shape : {img.shape}   dtype={img.dtype}")
    print(f"  Label       : {lbl.item()}  (0=normal, 1=anomalous)")
    print(f"  Mask shape  : {msk.shape}   unique values={msk.unique().tolist()}")
    print(f"  Meta        : {meta}")

    # ── Test 2: all categories, train split ───────────────────────────────────
    print("\n[Test 2] All categories, split=train")
    ds_train = MVTecDataset(root=ROOT, split="train")
    print(f"  Total training samples: {len(ds_train)}")
    # All should be label=0 (normal only in train)
    all_labels = [ds_train.samples[i]["label"] for i in range(len(ds_train))]
    assert all(l == 0 for l in all_labels), "Train set should contain only normal samples!"
    print(f"  All labels == 0 (normal only): OK")

    # ── Test 3: DataLoader iteration ──────────────────────────────────────────
    print("\n[Test 3] DataLoader batch")
    loader = get_dataloader(ds, batch_size=8, num_workers=0)
    images, labels, masks, meta_list = next(iter(loader))
    print(f"  Batch images : {images.shape}")
    print(f"  Batch labels : {labels.tolist()}")
    print(f"  Batch masks  : {masks.shape}  max={masks.max().item():.2f}")
    print(f"  Categories   : {[m['category'] for m in meta_list]}")
    print(f"  Defect types : {[m['defect_type'] for m in meta_list]}")

    # ── Test 4: Few-shot sampling ─────────────────────────────────────────────
    print("\n[Test 4] Few-shot sampling (K=4, bottle)")
    ds_all = MVTecDataset(root=ROOT, category="bottle", split="test")
    imgs_fs, lbls_fs, msks_fs = ds_all.get_few_shot_samples("bottle", k=4)
    print(f"  Sampled images : {imgs_fs.shape}")
    print(f"  Labels         : {lbls_fs.tolist()}")

    # ── Test 5: Dataset stats ─────────────────────────────────────────────────
    print("\n[Test 5] Per-category stats (test split, all categories)")
    ds_full = MVTecDataset(root=ROOT, split="test")
    stats = ds_full.stats()
    print(f"  {'Category':<15} {'Normal':>8} {'Anomalous':>10} {'Defect types'}")
    print(f"  {'-'*55}")
    for cat in MVTEC_CATEGORIES:
        s = stats.get(cat, {})
        n   = s.get("normal", 0)
        a   = s.get("anomalous", 0)
        dts = ", ".join(sorted(s.get("defect_types", [])))
        print(f"  {cat:<15} {n:>8} {a:>10}   {dts}")

    print("\n" + "=" * 60)
    print("All tests passed. DataLoader is ready.")
    print("=" * 60)