"""MVTec AD dataset loader — 15 categories, train/test/ground_truth structure."""
from pathlib import Path
from typing import Optional, List, Dict, Union
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

def _default_transform(img_size: int = 224):
    return T.Compose([
        T.Resize(img_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class MVTecDataset(Dataset):
    """
    MVTec AD dataset.

    Returns: image (C,H,W), label (0=normal,1=anomalous), mask (1,H,W), meta dict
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
        cats = [category] if category else MVTEC_CATEGORIES
        if category:
            assert category in MVTEC_CATEGORIES, f"Unknown category: {category}"
        self.samples: List[Dict] = []
        for cat in cats:
            self._load(cat)

    def _load(self, cat: str):
        split_dir = self.root / cat / self.split
        if not split_dir.exists():
            raise FileNotFoundError(f"Not found: {split_dir}")
        for defect_dir in sorted(split_dir.iterdir()):
            if not defect_dir.is_dir():
                continue
            defect  = defect_dir.name
            label   = 0 if defect == "good" else 1
            for img_path in sorted(defect_dir.glob("*.png")):
                mask_path = None
                if label == 1 and self.split == "test":
                    mp = self.root / cat / "ground_truth" / defect / (img_path.stem + "_mask.png")
                    mask_path = mp if mp.exists() else None
                self.samples.append({
                    "image_path": img_path,
                    "mask_path":  mask_path,
                    "label":      label,
                    "category":   cat,
                    "defect_type": defect,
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
                "image_path": str(s["image_path"])}
        return image, torch.tensor(s["label"], dtype=torch.long), mask, meta
