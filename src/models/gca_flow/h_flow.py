"""
H-Flow block and GCA channel attention module — core components of GCAFlow.

H-Flow: affine coupling layer with hierarchical convolutional subnetwork
  Subnetwork: 5×5 conv → LayerNorm → inverted bottleneck (1×1→5×5→1×1, expand=4)

GCA: Global Context-Aware channel attention
  1×1 conv → softmax spatial attention → weighted sum → 1D adaptive conv → sigmoid
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Positional Encoding (2D) ─────────────────────────────────────────────────
class PositionalEncoding2D(nn.Module):
    def __init__(self, channels: int, max_h: int = 128, max_w: int = 128):
        super().__init__()
        # Split channels equally: first half encodes height, second half encodes width
        ch = channels // 2
        div = torch.exp(torch.arange(0, ch, 2).float() * -(math.log(10000.0) / ch))  # (ch//2,)

        h_pos = torch.arange(max_h).float().unsqueeze(1)  # (max_h, 1)
        w_pos = torch.arange(max_w).float().unsqueeze(1)  # (max_w, 1)

        # pe_h: sinusoidal encoding of height positions, shape (ch, max_h)
        pe_h = torch.zeros(ch, max_h)
        pe_h[0::2] = torch.sin(h_pos * div).t()   # (len(div), max_h)
        pe_h[1::2] = torch.cos(h_pos * div).t()

        # pe_w: sinusoidal encoding of width positions, shape (ch, max_w)
        pe_w = torch.zeros(ch, max_w)
        pe_w[0::2] = torch.sin(w_pos * div).t()
        pe_w[1::2] = torch.cos(w_pos * div).t()

        # Broadcast to (channels, max_h, max_w)
        pe = torch.zeros(channels, max_h, max_w)
        pe[:ch]       = pe_h.unsqueeze(2).expand(-1, -1, max_w)
        pe[ch:channels] = pe_w.unsqueeze(1).expand(-1, max_h, -1)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, C, H, W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[2], x.shape[3]
        return x + self.pe[:, :x.shape[1], :H, :W]


# ── Hierarchical Convolutional Subnetwork ─────────────────────────────────────
class HierarchicalSubnet(nn.Module):
    """
    Subnetwork inside each affine coupling layer.
    5×5 conv → LayerNorm → inverted bottleneck (expand α=4) → 5×5 conv → LayerNorm
    """
    def __init__(self, in_channels: int, out_channels: int, expand: int = 4):
        super().__init__()
        mid = in_channels * expand
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 5, padding=2, groups=1),
            nn.GroupNorm(1, in_channels),   # LayerNorm equivalent for 2D
            nn.GELU(),
            # inverted bottleneck: expand channels then compress
            nn.Conv2d(in_channels, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, in_channels, 1),
            nn.GELU(),
            nn.Conv2d(in_channels, out_channels, 5, padding=2),
            nn.GroupNorm(1, out_channels),
        )
        # zero-init last conv so flow starts as identity
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Affine Coupling Layer (H-Flow block) ─────────────────────────────────────
class HFlowBlock(nn.Module):
    """
    RealNVP-style affine coupling layer with H-subnet.
    Splits channels in half; one half conditions scale+shift for the other.
    """
    def __init__(self, channels: int, expand: int = 4):
        super().__init__()
        c_half = channels // 2
        self.subnet = HierarchicalSubnet(c_half, c_half * 2, expand=expand)
        self.pos_enc = PositionalEncoding2D(c_half)

    def forward(self, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)

        if not reverse:
            x1_cond = self.pos_enc(x1)
            st  = self.subnet(x1_cond)
            s, t = st.chunk(2, dim=1)
            s   = torch.tanh(s)
            x2_ = x2 * torch.exp(s) + t
            return torch.cat([x1, x2_], dim=1), s.sum(dim=(1, 2, 3))
        else:
            x1_cond = self.pos_enc(x1)
            st  = self.subnet(x1_cond)
            s, t = st.chunk(2, dim=1)
            s   = torch.tanh(s)
            x2_ = (x2 - t) * torch.exp(-s)
            return torch.cat([x1, x2_], dim=1)

    def nll(self, x: torch.Tensor) -> torch.Tensor:
        """Compute negative log-likelihood contribution."""
        out, log_det = self.forward(x, reverse=False)
        z = out
        nll = 0.5 * (z ** 2).sum(dim=(1, 2, 3)) - log_det
        return nll, out


class HFlowStack(nn.Module):
    """
    Stack of n H-Flow blocks with channel permutation between blocks.
    """
    def __init__(self, channels: int, n_blocks: int = 8, expand: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([
            HFlowBlock(channels, expand=expand) for _ in range(n_blocks)
        ])

    def nll_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (total_nll per sample, final z)."""
        total_nll = torch.zeros(x.shape[0], device=x.device)
        z = x
        for block in self.blocks:
            nll_i, z = block.nll(z)
            total_nll = total_nll + nll_i
            # channel permutation (flip)
            z = torch.flip(z, dims=[1])
        return total_nll, z


# ── GCA Channel Attention ─────────────────────────────────────────────────────
class GCAModule(nn.Module):
    """
    Global Context-Aware channel attention (Section 3.5 of GCAFlow paper).

    Steps:
      1. 1×1 conv → cross-channel dependencies
      2. softmax over spatial dim → global spatial attention weights
      3. matrix multiply → weighted global context per channel
      4. 1D conv (adaptive kernel size) → sigmoid → channel attention weights
      5. multiply with input
    """
    def __init__(self, channels: int):
        super().__init__()
        self.pw_conv = nn.Conv2d(channels, channels, 1)
        # adaptive kernel size k = ψ(C) as in ECA
        k = max(3, int(math.log2(channels) / 2) | 1)   # nearest odd
        self.eca    = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # step 1: cross-channel interaction
        q = self.pw_conv(x)                              # (B, C, H, W)
        # step 2: softmax spatial attention
        q_flat = q.view(B, C, -1)                        # (B, C, HW)
        attn   = F.softmax(q_flat, dim=-1)               # (B, C, HW)
        # step 3: weighted sum → global context
        v_flat = x.view(B, C, -1)                        # (B, C, HW)
        ctx    = (attn * v_flat).sum(dim=-1)             # (B, C)
        # step 4: 1D conv + sigmoid → channel weights
        ctx    = ctx.unsqueeze(1)                        # (B, 1, C)
        w      = self.sigmoid(self.eca(ctx))             # (B, 1, C)
        w      = w.squeeze(1).view(B, C, 1, 1)          # (B, C, 1, 1)
        return x * w
