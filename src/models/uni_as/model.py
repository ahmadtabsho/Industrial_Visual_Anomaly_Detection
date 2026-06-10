"""
UniAS: Unified Anomaly Segmentation.

Paper: Ma et al., "Towards Accurate Unified Anomaly Segmentation" (arXiv:2501.12295)

Architecture (exact per paper §3 and supplementary):
  1. EfficientNet-B4 backbone (pretrained, frozen) → K=4 feature levels
     stages 1-4 at 112×112×24, 56×56×32, 28×28×56, 14×14×112 (for 224 input)
  2. Multi-level hybrid decoder: K=4 levels of (Transformer + MGG-CNN)
     - Transformer: Mask2Former-style cross-attention + self-attention + FFN
     - MGG-CNN: multi-granularity local refinement (4 parallel branches)
  3. Sample-Aware Reweighting (SAR) query via CBAM on highest-level features
  4. Anomaly map: product of cosine-distance maps from all K levels

Hyperparameters (§4.3):
  img_size   : 224×224
  query_dim  : 256 (C')
  n_levels   : 4  (EfficientNet stages 1-4)
  n_heads    : 8  (d_model=256, head_dim=32)
  ffn_dim    : 1024 (4× d_model)
  batch_size : 64  (full run; use grad accumulation if GPU-limited)
  lr         : 1e-4, StepLR × 0.1 every 400 epochs
  epochs     : 1000

Training loss: CosDis + MSE on reconstructed vs. extracted features per level
Inference: multiply K cosine-distance maps → final anomaly map
"""
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from .mgg_cnn import MGGCNN


class CBAMSpatial(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx  = x.max(dim=1, keepdim=True).values
        sp  = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * sp


class CBAMChannel(nn.Module):
    def __init__(self, channels: int, r: int = 16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // r),
            nn.ReLU(),
            nn.Linear(channels // r, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        avg = x.mean(dim=(2, 3))
        mx  = x.amax(dim=(2, 3))
        w   = self.fc(avg) + self.fc(mx)
        return x * w.view(B, C, 1, 1)


class SARQuery(nn.Module):
    """Sample-Aware Reweighting: uses CBAM on highest-level features to initialise queries."""
    def __init__(self, channels: int, query_dim: int = 256):
        super().__init__()
        self.cbam_ch  = CBAMChannel(channels)
        self.cbam_sp  = CBAMSpatial()
        self.proj     = nn.Linear(channels, query_dim)

    def forward(self, query: torch.Tensor, high_feat: torch.Tensor) -> torch.Tensor:
        """
        query    : (B, N, C_q)  — learnable query
        high_feat: (B, C, H, W) — highest semantic feature (stage 4)
        Returns reweighted query: (B, N, C_q)
        """
        feat_w = self.cbam_ch(high_feat)
        feat_w = self.cbam_sp(feat_w)
        B, C, H, W = feat_w.shape
        feat_flat = feat_w.view(B, C, H * W).permute(0, 2, 1)  # (B, HW, C)
        feat_proj = self.proj(feat_flat)                         # (B, HW, C_q)
        return query + feat_proj[:, :query.shape[1], :]


class TransformerBlock(nn.Module):
    """Mask2Former-style: Cross-Attention → Self-Attention → FFN."""
    def __init__(self, d_model: int, n_heads: int = 8, ffn_dim: int = 1024, dropout: float = 0.0):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.self_attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn        = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q2, _ = self.cross_attn(q, kv, kv)
        q = self.norm1(q + q2)
        q2, _ = self.self_attn(q, q, q)
        q = self.norm2(q + q2)
        q = self.norm3(q + self.ffn(q))
        return q


class UniASLevel(nn.Module):
    """One level of the UniAS multi-level decoder."""
    def __init__(self, feat_ch: int, query_dim: int, n_heads: int = 8, ffn_dim: int = 1024):
        super().__init__()
        # project feature (original + gaussian residual = 2×feat_ch) to query_dim
        self.feat_proj = nn.Conv2d(feat_ch * 2, query_dim, 1)
        self.transformer = TransformerBlock(query_dim, n_heads=n_heads, ffn_dim=ffn_dim)
        self.mgg_cnn   = MGGCNN(query_dim)
        # reconstruction head: query_dim → feat_ch*2 (back to feature space)
        self.rec_head  = nn.Linear(query_dim, query_dim)
        self.unpatch   = nn.Linear(query_dim, feat_ch * 2)

    def forward(self, query: torch.Tensor, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        query: (B, N, C_q)    shared learnable query
        feat : (B, C*2, H, W) cat([gaussian_feat, gaussian_feat - feat])
        Returns: (updated_query, reconstructed_feat_spatial)
        """
        B, C2, H, W = feat.shape
        N_feat = H * W

        # project feature → kv sequence
        proj = self.feat_proj(feat)                              # (B, C_q, H, W)
        kv   = proj.view(B, proj.shape[1], N_feat).permute(0, 2, 1)  # (B, N_feat, C_q)

        # transformer cross-attention: query attends to feature kv
        q_out = self.transformer(query, kv)                      # (B, N_q, C_q)

        # MGG-CNN: reshape query to spatial grid, apply local CNN, flatten back
        N_q  = q_out.shape[1]
        Hq   = Wq = int(N_q ** 0.5)
        q_spat = q_out[:, :Hq*Wq].permute(0, 2, 1).view(B, -1, Hq, Wq)
        q_spat = self.mgg_cnn(q_spat)
        q_out2 = q_spat.view(B, -1, Hq*Wq).permute(0, 2, 1)   # (B, N_q, C_q)

        # reconstruct feature from updated query → upsample to feature resolution
        rec      = self.rec_head(q_out2)                        # (B, N_q, C_q)
        rec_spat = rec.permute(0, 2, 1).view(B, -1, Hq, Wq)
        rec_full = F.interpolate(rec_spat, size=(H, W), mode="bilinear", align_corners=False)
        rec_out  = self.unpatch(rec_full.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # (B, C*2, H, W)

        return q_out2, rec_out


# EfficientNet-B4 feature channels (timm features_only, out_indices=(0,1,2,3), 224×224 input)
# Verified empirically: index 0: 112×112×24, index 1: 56×56×32,
#                       index 2: 28×28×56,   index 3: 14×14×160
_EFFB4_FEAT_CHANNELS = [24, 32, 56, 160]


class UniAS(nn.Module):
    def __init__(
        self,
        img_size:   int = 224,   # paper: 224×224 (§4.3)
        query_dim:  int = 256,   # paper: C'=256
        n_levels:   int = 4,     # paper: K=4 (EfficientNet stages 1-4)
        n_heads:    int = 8,     # 8 heads × 32 head_dim = 256 d_model
        ffn_dim:    int = 1024,  # 4 × query_dim
    ):
        super().__init__()
        self.img_size  = img_size
        self.n_levels  = n_levels
        self.query_dim = query_dim

        # EfficientNet-B4 backbone (frozen), stages 1-4
        # out_indices=(1,2,3,4): stage1=112×112×24, stage2=56×56×32,
        #                        stage3=28×28×56,   stage4=14×14×112
        # out_indices=(0,1,2,3) → strides [2,4,8,16] → 112,56,28,14 spatial sizes
        # Verified: channels [24, 32, 56, 160] for 224×224 input
        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=True,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        # Gaussian filter for neighbourhood aggregation (σ=1, k=3 per supplementary)
        self.gauss_kernel = self._make_gaussian_kernel(sigma=1.0, size=3)

        feat_channels = _EFFB4_FEAT_CHANNELS   # [24, 32, 56, 112]

        # SAR query initialised from highest-level feature (stage 4 at 14×14)
        self.sar = SARQuery(feat_channels[-1], query_dim=query_dim)

        # N patches = (img_size // 16)^2 = 14^2 = 196 (coarsest stage 4 at 14×14)
        # Paper supplementary: "patch size for each level is 8, 4, 2 and 1 pixel(s)"
        # → all levels have (112/8)^2 = (56/4)^2 = (28/2)^2 = (14/1)^2 = 196 patches
        n_patches = (img_size // 16) ** 2
        self.query_init = nn.Parameter(
            torch.randn(1, n_patches, query_dim)
        )

        # Multi-level decoder: coarse (stage 4) → fine (stage 1)
        self.levels = nn.ModuleList([
            UniASLevel(feat_channels[n_levels - 1 - i], query_dim, n_heads, ffn_dim)
            for i in range(n_levels)
        ])

    @staticmethod
    def _make_gaussian_kernel(sigma: float = 1.0, size: int = 3) -> torch.Tensor:
        coords = torch.arange(size).float() - size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        k = g.outer(g)
        return k.unsqueeze(0).unsqueeze(0)  # (1,1,3,3)

    def _gaussian_filter(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        k = self.gauss_kernel.to(x.device).expand(C, 1, -1, -1)
        return F.conv2d(x, k, padding=1, groups=C)

    @torch.no_grad()
    def _extract_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Returns 4 features [stage1_cat, stage2_cat, stage3_cat, stage4_cat]
        where each is cat([gaussian(f), gaussian(f) - f]) — channels doubled."""
        raw_feats = self.backbone(x)   # list of 4 tensors at stages 1-4
        feats = []
        for f in raw_feats:
            g = self._gaussian_filter(f)
            feats.append(torch.cat([g, g - f], dim=1))
        return feats   # [s1_cat, s2_cat, s3_cat, s4_cat]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Training: returns mean reconstruction loss (CosDis + MSE) across levels."""
        feats = self._extract_features(x)

        B = x.shape[0]
        # SAR query init from highest semantic level (stage 4, feats[-1])
        hf = feats[-1][:, :feats[-1].shape[1]//2]   # original portion (un-doubled)
        q0 = self.query_init.expand(B, -1, -1).clone()
        q  = self.sar(q0, hf)

        total_loss = 0.0
        # Iterate from coarse (stage 4) to fine (stage 1) — reversed feat order
        for level, feat in zip(self.levels, reversed(feats)):
            q, rec = level(q, feat)
            orig   = feat
            rec_up = F.interpolate(rec, size=orig.shape[2:], mode="bilinear", align_corners=False)
            cos_loss = (1 - F.cosine_similarity(
                rec_up.reshape(B, -1), orig.reshape(B, -1)
            )).mean()
            mse_loss = F.mse_loss(rec_up, orig)
            total_loss = total_loss + cos_loss + mse_loss

        return total_loss / self.n_levels

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          img_scores : (B,) — image-level anomaly score (max of pixel map)
          pixel_maps : (B, 1, img_size, img_size)
        """
        feats = self._extract_features(x)

        B = x.shape[0]
        hf = feats[-1][:, :feats[-1].shape[1]//2]
        q  = self.sar(self.query_init.expand(B, -1, -1).clone(), hf)

        anomaly_maps = []
        for level, feat in zip(self.levels, reversed(feats)):
            q, rec = level(q, feat)
            orig   = feat
            rec_up = F.interpolate(rec, size=orig.shape[2:], mode="bilinear", align_corners=False)
            # cosine distance per spatial location
            orig_n = F.normalize(orig, dim=1)
            rec_n  = F.normalize(rec_up, dim=1)
            cos_dist = (1 - (orig_n * rec_n).sum(dim=1, keepdim=True))  # (B,1,H,W)
            cos_dist = F.interpolate(cos_dist, size=(self.img_size, self.img_size),
                                     mode="bilinear", align_corners=False)
            anomaly_maps.append(cos_dist)

        # Multiply all K anomaly maps — product of coarse-to-fine (paper §3.4)
        amap = anomaly_maps[0]
        for m in anomaly_maps[1:]:
            amap = amap * m

        img_scores = amap.view(B, -1).max(dim=1).values
        return img_scores, amap
