"""
BTAD (BeanTech Anomaly Detection) dataset loader.
Structure:
  BTech_Dataset_transformed/
    {01,02,03}/
      train/ok/          ← normal training images
      test/
        ok/              ← normal test images
        ko/              ← anomalous test images
      ground_truth/ko/   ← binary masks
"""
from pathlib import Path
from typing import Optional, List, Dict
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

BTAD_CATEGORIES = ["01", "02", "03"]

def _default_transform(img_size: int = 256):
    return T.Compose([
        T.Resize(img_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class BTADDataset(Dataset):
    """
    BTAD dataset loader.
    split: "train" | "test"
    """
    def __init__(
        self,
        root: str,
        category: Optional[str] = None,
        split: str = "test",
        transform=None,
        img_size: int = 256,
        mask_size: Optional[int] = None,
    ):
        assert split in ("train", "test")
        self.root      = Path(root) / "BTech_Dataset_transformed"
        self.split     = split
        self.transform = transform or _default_transform(img_size)
        self.mask_size = mask_size if mask_size is not None else img_size
        cats = [category] if category else BTAD_CATEGORIES
        if category:
            assert category in BTAD_CATEGORIES, f"Unknown category: {category}"
        self.samples: List[Dict] = []
        for cat in cats:
            self._load(cat)

    def _load(self, cat: str):
        split_dir = self.root / cat / self.split
        if not split_dir.exists():
            return
        for subdir in sorted(split_dir.iterdir()):
            if not subdir.is_dir():
                continue
            tag   = subdir.name   # "ok" or "ko"
            label = 0 if tag == "ok" else 1
            for img_path in sorted(subdir.glob("*")):
                if img_path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
                    continue
                mask_path = None
                if label == 1 and self.split == "test":
                    mp = self.root / cat / "ground_truth" / tag / img_path.name
                    if not mp.exists():
                        mp = mp.with_suffix(".png")
                    mask_path = mp if mp.exists() else None
                self.samples.append({
                    "image_path":  img_path,
                    "mask_path":   mask_path,
                    "label":       label,
                    "category":    cat,
                    "defect_type": tag,
                })

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = self.transform(Image.open(s["image_path"]).convert("RGB"))
        if s["mask_path"] is not None and s["mask_path"].exists():
            msk = Image.open(s["mask_path"]).convert("L").resize(
                (self.mask_size, self.mask_size), Image.NEAREST)
            mask = (torch.from_numpy(np.array(msk, np.float32) / 255.0).unsqueeze(0) > 0.5).float()
        else:
            mask = torch.zeros(1, self.mask_size, self.mask_size)
        meta = {"category": s["category"], "defect_type": s["defect_type"],
                "image_path": str(s["image_path"])}
        return image, torch.tensor(s["label"], dtype=torch.long), mask, meta
