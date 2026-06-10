"""
KAIST Dual-KD full model.

Paper: "Generalist Multi-Class Anomaly Detection via Distillation to Two
        Heterogeneous Student Networks" (arXiv:2509.24448)

Architecture:
  Teacher (T): DINOv2-ViT-B/14-reg4 — frozen, pretrained
  Decoder Student (SD): Dinomaly-style ViT-B decoder
  Encoder Student (SE): ViT-B encoder trained from scratch

Loss:
  L_SD = (1/2) * sum_{i=1}^{2} [1 - cos(F_T_i, F_SD_i)]
         where F_T_i and F_SD_i are grouped mid-level features

  L_SE = (1/m) * sum_{j=1}^{m} ||CLS_T_j - CLS_SE_j||^2

  Noisy-OR: P(x) = sigmoid(-L_SE) * sigmoid(-L_SD)
  L_total = -BCE(P(x), y=1)  [all training samples are normal, y=1]

Inference:
  L'_SE = ||CLS_T_m - CLS_SE_m||^2  (only last class token)
  Anomaly score: AC(x) = 1 - P(x)
  Pixel map: from decoder student patch feature cosine distance at each spatial location
"""
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from .students import DecoderStudent, EncoderStudent


class KAISTDualKD(nn.Module):
    def __init__(
        self,
        img_size:  int   = 392,
        drop_rate: float = 0.2,
    ):
        super().__init__()
        self.img_size = img_size

        # Teacher — DINOv2 ViT-B/14-reg4, frozen
        self.teacher = timm.create_model(
            "vit_base_patch14_reg4_dinov2",
            pretrained=True,
            num_classes=0,
            img_size=img_size,
        )
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.eval()

        self.n_blocks = len(self.teacher.blocks)  # 12
        self.embed_dim = self.teacher.embed_dim    # 768

        self.decoder_student  = DecoderStudent(drop_rate=drop_rate, img_size=img_size)
        self.encoder_student  = EncoderStudent(img_size=img_size)

    # ── Teacher forward ──────────────────────────────────────────────────────
    @torch.no_grad()
    def _teacher_forward(self, x: torch.Tensor):
        """Returns (patch_features_list, cls_tokens_list)."""
        patch_feats, cls_toks = [], []

        x_ = self.teacher.patch_embed(x)
        x_ = self.teacher._pos_embed(x_)   # handles CLS + reg tokens + pos embed correctly
        n_prefix = self.teacher.num_prefix_tokens  # 1 CLS + 4 reg = 5

        for block in self.teacher.blocks:
            x_ = block(x_)
            cls_toks.append(x_[:, 0])
            patch_feats.append(x_[:, n_prefix:])

        x_ = self.teacher.norm(x_)
        cls_toks[-1]    = x_[:, 0]
        patch_feats[-1] = x_[:, n_prefix:]
        return patch_feats, cls_toks

    # ── Group features for distillation loss ─────────────────────────────────
    @staticmethod
    def _group_features(features, group_size: int = 4):
        """Average consecutive groups of layer features."""
        n_groups = len(features) // group_size
        grouped  = []
        for i in range(n_groups):
            group = features[i*group_size : (i+1)*group_size]
            avg   = torch.stack(group, dim=0).mean(dim=0)   # (B, N, C)
            grouped.append(avg)
        return grouped  # list of n_groups tensors

    # ── Loss functions ────────────────────────────────────────────────────────
    def _loss_sd(
        self,
        teacher_patches: list,
        student_patches: list,
        n_groups: int = 2,
    ) -> torch.Tensor:
        """
        L_SD = (1/n_groups) * sum_i [1 - cos(F_T_i, F_SD_i)]
        Uses mid-level teacher layers (1-8 of 12, groups of 4).
        """
        t_mid = teacher_patches[2:10]  # mid-level layers 3-10 (1-indexed) per paper §3.2
        s_mid = student_patches        # all 12 student layers

        t_groups = self._group_features(t_mid, group_size=4)   # 2 groups
        s_groups = self._group_features(s_mid[:8], group_size=4)

        loss = 0.0
        for tg, sg in zip(t_groups, s_groups):
            tg_v = tg.reshape(tg.shape[0], -1)
            sg_v = sg.reshape(sg.shape[0], -1)
            cos = F.cosine_similarity(tg_v, sg_v, dim=-1)
            loss = loss + (1 - cos).mean()
        return loss / len(t_groups)

    def _loss_se(
        self,
        teacher_cls: list,
        student_cls: list,
    ) -> torch.Tensor:
        """
        L_SE = (1/m) * sum_j ||CLS_T_j - CLS_SE_j||^2
        """
        m = len(teacher_cls)
        loss = 0.0
        for t_cls, s_cls in zip(teacher_cls, student_cls):
            loss = loss + F.mse_loss(s_cls, t_cls)
        return loss / m

    # ── Training forward ──────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> Dict:
        teacher_patches, teacher_cls = self._teacher_forward(x)
        student_patches = self.decoder_student(x)
        student_cls     = self.encoder_student(x)

        l_sd = self._loss_sd(teacher_patches, student_patches)
        l_se = self._loss_se(teacher_cls, student_cls)

        # Noisy-OR combination: P(x) = sigmoid(-L_SE) * sigmoid(-L_SD)
        p_se  = torch.sigmoid(-l_se.unsqueeze(0))
        p_sd  = torch.sigmoid(-l_sd.unsqueeze(0))
        p_x   = p_se * p_sd
        # BCE loss treating all training samples as normal (y=1)
        l_total = -torch.log(p_x + 1e-8).mean()

        return {
            "loss":   l_total,
            "l_sd":   l_sd.item(),
            "l_se":   l_se.item(),
        }

    # ── Inference ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          img_scores  : (B,)  image-level anomaly scores
          pixel_maps  : (B, 1, H, W) pixel-level anomaly maps (upsampled to img_size)
        """
        teacher_patches, teacher_cls = self._teacher_forward(x)
        student_patches = self.decoder_student(x)
        student_cls     = self.encoder_student(x)

        # SE: only last class token
        l_se = F.mse_loss(student_cls[-1], teacher_cls[-1], reduction="none").mean(-1)  # (B,)

        # SD: cosine distance on last patch layer → pixel map
        t_last = teacher_patches[-1]  # (B, N, C)
        s_last = student_patches[-1]  # (B, N, C)
        cos_dist = 1 - F.cosine_similarity(t_last, s_last, dim=-1)   # (B, N)

        # resolve spatial shape
        n_patches = cos_dist.shape[1]
        h = w = int(n_patches ** 0.5)
        pixel_map = cos_dist.reshape(x.shape[0], 1, h, w)
        pixel_map = F.interpolate(pixel_map, size=(self.img_size, self.img_size),
                                  mode="bilinear", align_corners=False)

        # SD image score: mean cosine distance
        l_sd = cos_dist.mean(-1)  # (B,)

        # Noisy-OR image score (higher = more anomalous)
        p_se   = torch.sigmoid(-l_se)
        p_sd   = torch.sigmoid(-l_sd)
        p_x    = p_se * p_sd
        img_scores = 1 - p_x   # (B,)

        return img_scores, pixel_map

    def get_student_params(self):
        return list(self.decoder_student.parameters()) + list(self.encoder_student.parameters())
