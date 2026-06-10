"""
Student networks for KAIST Dual-KD.

DecoderStudent (SD):
  - Dinomaly-style ViT decoder
  - Takes input image, produces multi-level patch features
  - Trained via cosine similarity loss against teacher mid-level features
  - Uses Noisy Bottleneck (dropout p=0.2) to prevent identity shortcut

EncoderStudent (SE):
  - ViT-B encoder trained from scratch
  - Class token distillation from all 12 layers + final CLS token
"""
import torch
import torch.nn as nn
import timm
import math
from torch.utils.checkpoint import checkpoint as grad_ckpt


class NoisyBottleneck(nn.Module):
    """Randomly zeros patch tokens during training to prevent identity shortcut."""
    def __init__(self, drop_rate: float = 0.2):
        super().__init__()
        self.drop_rate = drop_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_rate == 0:
            return x
        # x: (B, N+1, C) — keep CLS token, drop patch tokens randomly
        B, N, C = x.shape
        mask = torch.bernoulli(
            torch.full((B, N - 1, 1), 1 - self.drop_rate, device=x.device)
        )
        x_patch = x[:, 1:] * mask
        return torch.cat([x[:, :1], x_patch], dim=1)


class DecoderStudent(nn.Module):
    """
    Encoder-Decoder student (SD).
    Architecture mirrors DINOv2 ViT-B/14, but acts as a decoder:
    - Takes the same input image as teacher
    - Noisy Bottleneck applied at block 6 (midpoint)
    - Gradient checkpointing (use_checkpoint=True) cuts activation memory ~60%
    """
    def __init__(self, drop_rate: float = 0.2, img_size: int = 392,
                 patch_size: int = 14, use_checkpoint: bool = True):
        super().__init__()
        self.encoder = timm.create_model(
            "vit_base_patch14_reg4_dinov2",
            pretrained=False,
            num_classes=0,
            img_size=img_size,
        )
        self.n_blocks      = len(self.encoder.blocks)   # 12
        self.bottleneck    = NoisyBottleneck(drop_rate)
        self.use_checkpoint = use_checkpoint

    def forward(self, x: torch.Tensor):
        """Returns list of 12 intermediate patch-token features (B, N, C)."""
        patch_features = []

        x_ = self.encoder.patch_embed(x)
        x_ = self.encoder._pos_embed(x_)
        n_prefix = self.encoder.num_prefix_tokens

        for i, block in enumerate(self.encoder.blocks):
            if i == self.n_blocks // 2:
                x_ = self.bottleneck(x_)
            if self.use_checkpoint and self.training:
                x_ = grad_ckpt(block, x_, use_reentrant=False)
            else:
                x_ = block(x_)
            patch_features.append(x_[:, n_prefix:])

        x_ = self.encoder.norm(x_)
        patch_features[-1] = x_[:, n_prefix:]
        return patch_features


class EncoderStudent(nn.Module):
    """
    Encoder-Encoder student (SE).
    Identical architecture to DINOv2-ViT-B/14, trained from scratch.
    Outputs class tokens from all 12 blocks.
    Gradient checkpointing halves activation memory during training.
    """
    def __init__(self, img_size: int = 392, use_checkpoint: bool = True):
        super().__init__()
        self.encoder = timm.create_model(
            "vit_base_patch14_reg4_dinov2",
            pretrained=False,
            num_classes=0,
            img_size=img_size,
        )
        self.n_blocks      = len(self.encoder.blocks)
        self.use_checkpoint = use_checkpoint

    def forward(self, x: torch.Tensor):
        """Returns list of CLS tokens (B, C) from each of the 12 blocks + final."""
        cls_tokens = []

        x_ = self.encoder.patch_embed(x)
        x_ = self.encoder._pos_embed(x_)

        for block in self.encoder.blocks:
            if self.use_checkpoint and self.training:
                x_ = grad_ckpt(block, x_, use_reentrant=False)
            else:
                x_ = block(x_)
            cls_tokens.append(x_[:, 0])

        x_ = self.encoder.norm(x_)
        cls_tokens[-1] = x_[:, 0]
        return cls_tokens
