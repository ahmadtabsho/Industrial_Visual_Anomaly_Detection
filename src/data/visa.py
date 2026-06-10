"""
VisA dataset loader.
Structure:
  {category}/
    Data/
      Images/
        Anomaly/  ← anomalous images
        Normal/   ← normal images
      Masks/
        Anomaly/  ← pixel masks (only for anomalous)
    image_anno.csv  ← all images (no split column)
  split_csv/1cls.csv  ← official train/test split (columns: object,split,label,image,mask)
"""
from pathlib import Path
from typing import Optional, List, Dict
import csv
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

VISA_CATEGORIES = [
    "candle", "capsules", "cashew", "chewinggum", "fryum",
    "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
]

def _default_transform(img_size: int = 224):
    return T.Compose([
        T.Resize(img_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class VisADataset(Dataset):
    """
    VisA anomaly detection dataset.
    Uses image_anno.csv for train/test splits.
    split: "train" | "test"
    """
    def __init__(
        self,
        root: str,
        category: Optional[str] = None,
        split: str = "test",
        transform=None,
        img_size: int = 224,
        mask_size: Optional[int] = None,
    ):
        assert split in ("train", "test")
        self.root      = Path(root)
        self.split     = split
        self.transform = transform or _default_transform(img_size)
        self.mask_size = mask_size if mask_size is not None else img_size
        cats = [category] if category else VISA_CATEGORIES
        if category:
            assert category in VISA_CATEGORIES, f"Unknown category: {category}"
        self.samples: List[Dict] = []
        for cat in cats:
            self._load(cat)

    def _load(self, cat: str):
        # Use split_csv/1cls.csv (official split: columns object,split,label,image,mask)
        split_csv = self.root / "split_csv" / "1cls.csv"
        if split_csv.exists():
            with open(split_csv, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("object", "").lower() != cat.lower():
                        continue
                    if row.get("split", "").lower() != self.split:
                        continue
                    label_str = row.get("label", "normal")
                    label = 0 if label_str.lower() == "normal" else 1
                    img_rel = row.get("image", "")
                    img_path = self.root / img_rel if not img_rel.startswith("/") else Path(img_rel)
                    mask_path = None
                    if label == 1:
                        mask_rel = row.get("mask", "")
                        if mask_rel and mask_rel.strip():
                            mp = self.root / mask_rel if not mask_rel.startswith("/") else Path(mask_rel)
                            mask_path = mp if mp.exists() else None
                    if img_path.exists():
                        self.samples.append({
                            "image_path":  img_path,
                            "mask_path":   mask_path,
                            "label":       label,
                            "category":    cat,
                            "defect_type": "anomaly" if label else "good",
                        })
            return
        # Fallback: image_anno.csv (no split column — use all as test)
        csv_path = self.root / cat / "image_anno.csv"
        if not csv_path.exists():
            return
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                label_str = row.get("label", "normal")
                label = 0 if label_str.lower() == "normal" else 1
                if self.split == "train" and label != 0:
                    continue
                img_rel = row.get("image", "")
                img_path = self.root / img_rel if not img_rel.startswith("/") else Path(img_rel)
                mask_path = None
                if label == 1:
                    mask_rel = row.get("mask", "")
                    if mask_rel and mask_rel.strip():
                        mp = self.root / mask_rel if not mask_rel.startswith("/") else Path(mask_rel)
                        mask_path = mp if mp.exists() else None
                if img_path.exists():
                    self.samples.append({
                        "image_path":  img_path,
                        "mask_path":   mask_path,
                        "label":       label,
                        "category":    cat,
                        "defect_type": "anomaly" if label else "good",
                    })

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = self.transform(Image.open(s["image_path"]).convert("RGB"))
        if s["mask_path"] is not None and s["mask_path"].exists():
            msk = Image.open(s["mask_path"]).convert("L").resize(
                (self.mask_size, self.mask_size), Image.NEAREST)
            arr = np.array(msk, np.uint8)
            # VisA masks use values {0,1}; MVTec uses {0,255} — handle both
            mask = (torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0))
        else:
            mask = torch.zeros(1, self.mask_size, self.mask_size)
        meta = {"category": s["category"], "defect_type": s["defect_type"],
                "image_path": str(s["image_path"])}
        return image, torch.tensor(s["label"], dtype=torch.long), mask, meta
