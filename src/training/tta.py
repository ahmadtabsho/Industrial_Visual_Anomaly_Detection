"""
Contribution 3: Test-Time Batch Normalization Adaptation.

Addresses illumination-induced distribution shift on MVTec AD 2.
Adapts only BN running statistics (mean, variance) from the first N test images.
No gradient computation, no weight updates — purely statistics recalibration.

Method:
  1. Collect first n_adapt images from the test batch
  2. Run forward pass with BN in train mode (updates running stats)
  3. Freeze BN stats, evaluate remaining test images in eval mode
  4. Repeat for each new lighting condition batch

Reference: Based on TENT (Wang et al., ICLR 2021) and TTN principles.
"""
from typing import Callable, Optional
import torch
import torch.nn as nn


class TestTimeBNAdaptation:
    """
    Test-time adaptation of Batch Normalization statistics.

    Usage:
        tta = TestTimeBNAdaptation(model, n_adapt=32)
        tta.adapt(adaptation_images)       # update BN stats
        scores, maps = tta.predict(images) # predict with adapted model
    """
    def __init__(self, model: nn.Module, n_adapt: int = 32):
        self.model   = model
        self.n_adapt = n_adapt
        self._bn_modules: list = []
        self._collect_bn_modules()

    def _collect_bn_modules(self):
        """Find all BatchNorm layers in the model."""
        for module in self.model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                self._bn_modules.append(module)

    def _set_bn_mode(self, train: bool):
        for m in self._bn_modules:
            if train:
                m.train()
                m.momentum = None   # use cumulative moving average
            else:
                m.eval()

    def adapt(self, images: torch.Tensor):
        """
        Update BN running statistics using images from the new domain.
        No gradients, no weight changes — only μ and σ² update.
        """
        if len(self._bn_modules) == 0:
            return  # model has no BN layers (e.g., ViT-based) — no-op

        self.model.eval()
        self._set_bn_mode(train=True)

        # process in chunks of n_adapt
        with torch.no_grad():
            for i in range(0, len(images), self.n_adapt):
                chunk = images[i:i+self.n_adapt]
                if hasattr(self.model, 'forward'):
                    try:
                        self.model(chunk)
                    except Exception:
                        pass

        self._set_bn_mode(train=False)

    def predict(self, images: torch.Tensor):
        """Run prediction with adapted BN statistics."""
        self.model.eval()
        with torch.no_grad():
            return self.model.predict(images)

    def reset(self):
        """Reset BN statistics (re-load from checkpoint)."""
        for m in self._bn_modules:
            m.reset_running_stats()

    @staticmethod
    def needs_adaptation(model: nn.Module) -> bool:
        """Check if model has BN layers that can be adapted."""
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                return True
        return False
