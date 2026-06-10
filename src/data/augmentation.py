from pathlib import Path
from typing import Optional, List
import random
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


class DTDAugmentor:
    """
    Generates pseudo-anomaly overlays from DTD textures, following CutPaste/DRAEM style.
    Blends a random texture patch onto a normal image at a random location.
    Returns: (augmented_image, anomaly_mask)
    """
    def __init__(self, dtd_root: Optional[str] = None, img_size: int = 224):
        self.img_size = img_size
        self.textures: List[Path] = []
        if dtd_root and Path(dtd_root).exists():
            for ext in ("*.jpg", "*.png", "*.jpeg"):
                self.textures.extend(Path(dtd_root).rglob(ext))
        self.to_tensor = T.Compose([
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.unnorm = T.Compose([
            T.Normalize([-0.485/0.229, -0.456/0.224, -0.406/0.225],
                        [1/0.229, 1/0.224, 1/0.225]),
        ])

    def _random_texture_patch(self, size: int) -> np.ndarray:
        if self.textures:
            path = random.choice(self.textures)
            try:
                tex = Image.open(path).convert("RGB")
                w, h = tex.size
                if w >= size and h >= size:
                    x = random.randint(0, w - size)
                    y = random.randint(0, h - size)
                    return np.array(tex.crop((x, y, x + size, y + size)), np.uint8)
            except Exception:
                pass
        # fallback: random noise
        return np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)

    def augment(self, image_tensor: torch.Tensor):
        """
        image_tensor: (3, H, W) normalised tensor
        Returns: (augmented_tensor, mask_tensor)  mask: (1, H, W) binary
        """
        H, W = image_tensor.shape[1], image_tensor.shape[2]
        patch_size = random.randint(H // 8, H // 3)
        tex = self._random_texture_patch(patch_size)

        # random location
        x = random.randint(0, W - patch_size)
        y = random.randint(0, H - patch_size)

        # mask
        mask = torch.zeros(1, H, W)
        mask[0, y:y+patch_size, x:x+patch_size] = 1.0

        # blend texture onto image (un-normalise → blend → re-normalise)
        img_np = self.unnorm(image_tensor).permute(1, 2, 0).numpy()
        img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
        alpha  = random.uniform(0.3, 0.7)
        img_np[y:y+patch_size, x:x+patch_size] = (
            (1 - alpha) * img_np[y:y+patch_size, x:x+patch_size] + alpha * tex
        ).clip(0, 255).astype(np.uint8)
        augmented = self.to_tensor(Image.fromarray(img_np))
        return augmented, mask


def generate_pseudo_anomaly(
    image_tensor: torch.Tensor,
    dtd_root: Optional[str] = None,
    augmentor: Optional[DTDAugmentor] = None,
):
    """Convenience wrapper — creates an augmentor on-the-fly if needed."""
    if augmentor is None:
        augmentor = DTDAugmentor(dtd_root, img_size=image_tensor.shape[-1])
    return augmentor.augment(image_tensor)
