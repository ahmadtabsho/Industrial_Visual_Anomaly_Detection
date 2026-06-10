"""
Multi-Granularity Gated CNN (MGG-CNN) — core module of UniAS.

Architecture (from paper Section 3.3.1):
  4 parallel branches with different receptive fields:
    Branch 1: Conv1×1
    Branch 2: Conv3×3 × 1
    Branch 3: Conv3×3 × 2
    Branch 4: Conv3×3 × 3
  Each branch output gated by GELU
  All branch outputs summed → multi-granularity local features
"""
import torch
import torch.nn as nn


class ConvBN(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
        )


class MGGCNN(nn.Module):
    """
    Multi-Granularity Gated CNN block.

    Input : (B, C', H, W)  — output from transformer cross-attention
    Output: (B, C', H, W)  — refined with local multi-granularity features
    """
    def __init__(self, channels: int):
        super().__init__()
        # Branch 1: 1×1
        self.b1 = nn.Conv2d(channels, channels, 1)

        # Branch 2: 3×3 × 1 stack
        self.b2 = ConvBN(channels, channels, 3, p=1)

        # Branch 3: 3×3 × 2 stacked convolutions
        self.b3 = nn.Sequential(
            ConvBN(channels, channels, 3, p=1),
            ConvBN(channels, channels, 3, p=1),
        )

        # Branch 4: 3×3 × 3 stacked convolutions
        self.b4 = nn.Sequential(
            ConvBN(channels, channels, 3, p=1),
            ConvBN(channels, channels, 3, p=1),
            ConvBN(channels, channels, 3, p=1),
        )

        self.gate = nn.GELU()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        out = (
            self.gate(self.b1(x)) +
            self.gate(self.b2(x)) +
            self.gate(self.b3(x)) +
            self.gate(self.b4(x))
        )
        # LayerNorm: transpose to (B, H, W, C), norm, transpose back
        out = out.permute(0, 2, 3, 1)
        out = self.norm(out)
        out = out.permute(0, 3, 1, 2)
        return x + out  # residual
