"""
PA-CLIP: Zero-Shot Anomaly Detection through Pseudo-Anomaly Awareness.

Paper: Pan et al., "PA-CLIP" (arXiv:2503.01292)

Architecture:
  1. Multi-Scale Feature Aggregation:
     - CLIP ViT-L/14 image encoder for patch features
     - Text prompts: "a photo of normal/defective {category}"
     - Multi-scale aggregation: receptive fields r ∈ {1, 3, 5}
     - Top-10% most normal images selected by CLS similarity

  2. Dual Memory Bank (built from test images — zero-shot):
     - M_Normal: from top-10% normal images
     - M_Full:   from all images

  3. PAD Decision Module:
     S_final = S_full - α * S_normal * I(S_norm ≤ τ)

No training required — purely inference-time adaptation.
"""
from typing import List, Optional, Tuple, Dict
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip

from .memory_bank import DualMemoryBank


class MultiScaleAggregator(nn.Module):
    """
    Aggregates patch features at multiple receptive field scales r ∈ {1, 3, 5}.
    For scale r: F_r(p) = (1/r^2) * sum_{i,j in N_r(p)} f_{i,j}
    """
    def __init__(self, scales: List[int] = (1, 3, 5)):
        super().__init__()
        self.scales = scales
        self.kernels = {}

    def forward(self, patch_feats: torch.Tensor) -> List[torch.Tensor]:
        """
        patch_feats: (B, N, C) where N = H_p * W_p
        Returns: list of (B, N, C) one per scale
        """
        B, N, C = patch_feats.shape
        H_p = W_p = int(N ** 0.5)
        # reshape to spatial
        feats_2d = patch_feats.permute(0, 2, 1).view(B, C, H_p, W_p)

        agg_list = []
        for r in self.scales:
            if r == 1:
                agg_list.append(patch_feats)
            else:
                # average pooling with kernel r
                pad   = r // 2
                pooled = F.avg_pool2d(feats_2d, r, stride=1, padding=pad)
                pooled = pooled[:, :, :H_p, :W_p]   # ensure same size
                agg_list.append(pooled.view(B, C, -1).permute(0, 2, 1))   # (B, N, C)
        return agg_list


class PACLIP(nn.Module):
    """
    PA-CLIP zero-shot anomaly detector.
    """
    def __init__(
        self,
        clip_model:  str   = "ViT-L-14-336",   # paper uses ViT-L/14@336
        pretrained:  str   = "openai",
        scales:      List  = (1, 3, 5),
        normal_ratio: float = 0.10,
        coreset_frac: float = 0.10,
        alpha:        float = 0.5,
        temperature:  float = 0.07,
        img_size:     int  = 336,              # native resolution of ViT-L/14@336
        device:       str  = "cuda",
    ):
        super().__init__()
        self.device      = device
        self.img_size    = img_size
        self.temperature = temperature

        # CLIP model
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms(
            clip_model, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(clip_model)
        self.clip = self.clip.to(device).eval()
        for p in self.clip.parameters():
            p.requires_grad_(False)

        self.aggregator = MultiScaleAggregator(scales=scales)
        self.memory     = DualMemoryBank(
            normal_ratio=normal_ratio,
            coreset_fraction=coreset_frac,
            alpha=alpha,
            device=device,
        )

        # Positive & negative text templates
        self.normal_templates   = ["a photo of a normal {cls}", "a flawless {cls}"]
        self.anomaly_templates  = ["a photo of a defective {cls}", "a damaged {cls}"]

        self._patch_h = None   # resolved after first image

    # ── Text embeddings ───────────────────────────────────────────────────────
    @torch.no_grad()
    def get_text_features(self, category: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (f_pos, f_neg) normalised text embeddings."""
        pos_texts = [t.format(cls=category) for t in self.normal_templates]
        neg_texts = [t.format(cls=category) for t in self.anomaly_templates]
        pos_tok = self.tokenizer(pos_texts).to(self.device)
        neg_tok = self.tokenizer(neg_texts).to(self.device)
        f_pos = self.clip.encode_text(pos_tok).float().mean(0, keepdim=True)
        f_neg = self.clip.encode_text(neg_tok).float().mean(0, keepdim=True)
        return F.normalize(f_pos, dim=-1), F.normalize(f_neg, dim=-1)

    # ── Visual feature extraction ─────────────────────────────────────────────
    @torch.no_grad()
    def get_visual_features(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        images: (B, 3, H, W) preprocessed for CLIP
        Returns (cls_feats, patch_feats):
          cls_feats  : (B, D_proj)  — projected to joint vision-language space
          patch_feats: (B, N, D_vis) — mean of patch tokens from layers 5,11,17,23
        Paper §3 (PA-CLIP): "we select layers 5, 11, 17, and 23" of ViT-L/14 (24 layers).
        """
        visual = self.clip.visual

        # CLS features projected to vision-language space (for text similarity)
        cls_feats = F.normalize(self.clip.encode_image(images).float(), dim=-1)

        # Hook intermediate transformer blocks 4, 10, 16, 22 (0-indexed = layers 5,11,17,23)
        TARGET_BLOCKS = [4, 10, 16, 22]
        layer_outs: Dict[int, torch.Tensor] = {}

        def make_hook(idx: int):
            def hook(m, inp, out):
                layer_outs[idx] = out
            return hook

        handles = [
            visual.transformer.resblocks[i].register_forward_hook(make_hook(i))
            for i in TARGET_BLOCKS
        ]
        _ = visual(images)
        for h in handles:
            h.remove()

        # Average patch tokens (excluding CLS at index 0) across the 4 selected layers
        feats_list = []
        for idx in TARGET_BLOCKS:
            tok = layer_outs[idx].float()   # (B, N+1, D_vis)
            if tok.dim() == 3:
                feats_list.append(F.normalize(tok[:, 1:], dim=-1))   # (B, N, D_vis)
            # (dim != 3 shouldn't happen for intermediate resblocks)

        if feats_list:
            patch_feats = torch.stack(feats_list, dim=0).mean(dim=0)   # (B, N, D_vis)
            patch_feats = F.normalize(patch_feats, dim=-1)
        else:
            patch_feats = cls_feats.unsqueeze(1).expand(-1, 256, -1)

        if self._patch_h is None:
            self._patch_h = int(patch_feats.shape[1] ** 0.5)

        return cls_feats, patch_feats

    # ── Build memory from test set ────────────────────────────────────────────
    def build_memory(self, dataloader, category: str):
        """
        Build dual memory banks from all test images (zero-shot).
        dataloader: yields (images, labels, masks, meta)
        images must already be preprocessed with CLIP preprocess.
        """
        f_pos, _ = self.get_text_features(category)
        all_patches, cls_sims = [], []

        for images, *_ in dataloader:
            images = images.to(self.device)
            cls_f, patch_f = self.get_visual_features(images)
            # CLS text similarity
            sim = (cls_f @ f_pos.T).squeeze(-1)  # (B,)
            cls_sims.append(sim.cpu())
            all_patches.append(patch_f.cpu())

        all_patches = torch.cat(all_patches, dim=0)   # (N, P, C)
        cls_sims    = torch.cat(cls_sims,    dim=0)   # (N,)
        self.memory.build(all_patches, cls_sims)

    # ── Inference ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        category: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        images: (B, 3, H, W) CLIP-preprocessed
        Returns:
          img_scores : (B,)
          pixel_maps : (B, 1, img_size, img_size)
        """
        f_pos, f_neg = self.get_text_features(category)
        cls_f, patch_f = self.get_visual_features(images)   # (B, C), (B, N, C)

        # Multi-scale aggregation and scoring
        agg_patches = self.aggregator(patch_f)   # list of (B, N, C)

        # Weighted combination across scales
        scale_weights = [0.5, 0.3, 0.2]
        combined = sum(w * p for w, p in zip(scale_weights, agg_patches))  # (B, N, C)

        # Memory bank scoring
        scores_dict = self.memory.score(combined)
        S_final = scores_dict["S_final"]   # (B, N)

        # Reshape to spatial map
        B, N = S_final.shape
        H_p = self._patch_h or int(N ** 0.5)
        W_p = H_p
        pixel_map = S_final.view(B, 1, H_p, W_p)
        pixel_map = F.interpolate(pixel_map, size=(self.img_size, self.img_size),
                                  mode="bilinear", align_corners=False)

        # Image-level score: weighted combo of CLS similarity + max pixel score
        text_score = 1 - (cls_f @ f_pos.T).squeeze(-1)   # (B,) higher = more anomalous
        pix_score  = pixel_map.view(B, -1).max(dim=1).values

        img_scores = 0.5 * text_score + 0.5 * pix_score

        return img_scores, pixel_map
