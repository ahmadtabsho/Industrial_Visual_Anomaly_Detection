"""
MVTec AD 2 dataset loader.
Structure:
  {category}/
    train/good/            ← normal training images
    validation/good/       ← normal validation images
    test_public/
      good/                ← normal test images
      bad/                 ← anomalous test images (multiple lighting conditions)
      ground_truth/bad/    ← binary masks
    test_private/          ← blind (no GT masks)
    test_private_mixed/    ← blind mixed-illumination (hardest split)
"""
from pathlib import Path
from typing import Optional, List, Dict
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

MVTEC_AD2_CATEGORIES = [
    "can", "fabric", "fruit_jelly", "rice",
    "sheet_metal", "vial", "wallplugs", "walnuts",
]

def _default_transform(img_size: int = 256):
    return T.Compose([
        T.Resize(img_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class MVTecAD2Dataset(Dataset):
    """
    MVTec AD 2 dataset.
    split: "train" | "validation" | "test_public" | "test_private" | "test_private_mixed"
    Only test_public has ground-truth masks.
    """
    def __init__(
        self,
        root: str,
        category: Optional[str] = None,
        split: str = "test_public",
        transform=None,
        img_size: int = 256,
        mask_size: Optional[int] = None,
    ):
        valid_splits = ("train", "validation", "test_public", "test_private", "test_private_mixed")
        assert split in valid_splits, f"split must be one of {valid_splits}"
        self.root      = Path(root)
        self.split     = split
        self.transform = transform or _default_transform(img_size)
        self.mask_size = mask_size if mask_size is not None else img_size
        cats = [category] if category else MVTEC_AD2_CATEGORIES
        if category:
            assert category in MVTEC_AD2_CATEGORIES, f"Unknown category: {category}"
        self.samples: List[Dict] = []
        for cat in cats:
            self._load(cat)

    def _load(self, cat: str):
        split_dir = self.root / cat / self.split
        if not split_dir.exists():
            return
        has_gt = self.split == "test_public"
        for subdir in sorted(split_dir.iterdir()):
            if not subdir.is_dir() or subdir.name == "ground_truth":
                continue
            defect = subdir.name
            label  = 0 if defect == "good" else 1
            for img_path in sorted(subdir.glob("*.png")):
                mask_path = None
                if label == 1 and has_gt:
                    mp = split_dir / "ground_truth" / defect / img_path.name
                    mask_path = mp if mp.exists() else None
                self.samples.append({
                    "image_path":  img_path,
                    "mask_path":   mask_path,
                    "label":       label,
                    "category":    cat,
                    "defect_type": defect,
                    "split":       self.split,
                })

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = self.transform(Image.open(s["image_path"]).convert("RGB"))
        if s["mask_path"] is not None:
            msk = Image.open(s["mask_path"]).convert("L").resize(
                (self.mask_size, self.mask_size), Image.NEAREST)
            mask = (torch.from_numpy(np.array(msk, np.float32) / 255.0).unsqueeze(0) > 0.5).float()
        else:
            mask = torch.zeros(1, self.mask_size, self.mask_size)
        meta = {"category": s["category"], "defect_type": s["defect_type"],
                "image_path": str(s["image_path"]), "split": s["split"]}
        return image, torch.tensor(s["label"], dtype=torch.long), mask, meta
