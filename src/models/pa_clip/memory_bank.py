"""
Dual Memory Bank for PA-CLIP.

Normal Memory Bank (M_Normal):
  Built from the top-10% most-normal images (by text-similarity to "normal" prompts).
  Applied content-adaptive augmentation before storing.
  Detects pseudo-anomalies (shadows, lighting artefacts) via cosine distance.

Full Memory Bank (M_Full):
  Built from all images (normal + potential anomalies).
  Detects all anomalous regions.

PAD (Pseudo-Anomaly-Aware Decision):
  S_final = S_full - α * S_norm * I(S_norm ≤ τ)
  Suppresses pseudo-anomaly responses while preserving true defects.
"""
from typing import Optional, List
import torch
import torch.nn.functional as F
import numpy as np


def _greedy_coreset_sampling(features: torch.Tensor, n_samples: int) -> torch.Tensor:
    """
    Greedy approximation for coreset selection.
    Selects n_samples representative features from a large pool.
    features: (N, C) normalised feature vectors
    Returns: (n_samples, C)
    """
    if features.shape[0] <= n_samples:
        return features
    selected = [torch.randint(0, features.shape[0], (1,)).item()]
    dists    = torch.full((features.shape[0],), float("inf"), device=features.device)
    for _ in range(n_samples - 1):
        last_feat = features[selected[-1]].unsqueeze(0)
        d = 1 - F.cosine_similarity(features, last_feat)
        dists = torch.minimum(dists, d)
        selected.append(dists.argmax().item())
    return features[selected]


class DualMemoryBank:
    """
    Dual memory bank: M_Normal (background patterns) and M_Full (all anomaly features).
    """
    def __init__(
        self,
        normal_ratio:     float = 0.10,
        coreset_fraction: float = 0.10,
        k_near:           int   = 3,
        k_min:            int   = 1,
        k_max:            int   = 5,
        alpha:            float = 0.5,
        tau_ratio:        float = 0.5,
        device:           str   = "cuda",
    ):
        self.normal_ratio     = normal_ratio
        self.coreset_fraction = coreset_fraction
        self.k_near           = k_near
        self.k_min            = k_min
        self.k_max            = k_max
        self.alpha            = alpha
        self.device           = device

        self.M_normal: Optional[torch.Tensor] = None  # (K_n, C)
        self.M_full:   Optional[torch.Tensor] = None  # (K_f, C)
        self.tau:      Optional[float]         = None

    def reset(self):
        """Clear memory banks so the same instance can be reused for a new category."""
        self.M_normal = None
        self.M_full   = None
        self.tau      = None

    def build(
        self,
        all_patch_feats: torch.Tensor,   # (N_images, N_patches, C)
        cls_similarities: torch.Tensor,  # (N_images,) similarity to "normal" text
    ):
        """Build both memory banks from test-set patch features."""
        N, P, C = all_patch_feats.shape
        all_flat = all_patch_feats.view(N * P, C)
        all_flat = F.normalize(all_flat, dim=-1)

        # Select top-10% most normal images
        n_normal = max(1, int(N * self.normal_ratio))
        normal_idx = cls_similarities.topk(n_normal).indices

        normal_flat = all_patch_feats[normal_idx].view(-1, C)
        normal_flat = F.normalize(normal_flat, dim=-1)

        # Coreset subsampling
        n_bank = max(100, int(len(all_flat) * self.coreset_fraction))
        self.M_full   = _greedy_coreset_sampling(all_flat,    n_bank).to(self.device)
        n_norm_bank   = max(50,  int(len(normal_flat) * self.coreset_fraction))
        self.M_normal = _greedy_coreset_sampling(normal_flat, n_norm_bank).to(self.device)

        # τ: median of M_Normal scores on normal images → threshold for pseudo-anomaly
        self.tau = self._knn_score(normal_flat.to(self.device), self.M_normal).median().item()

    def _knn_score(self, query: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        """
        k-NN distance scoring: mean of top-k minimum cosine distances.
        query: (Q, C), bank: (K, C) — both L2-normalised
        Returns: (Q,) score per patch
        """
        sims  = query @ bank.T   # (Q, K) cosine similarities
        dists = 1 - sims         # (Q, K) cosine distances
        k = min(self.k_max, dists.shape[1])
        top_k_dists, _ = dists.topk(k, dim=1, largest=False)
        # adaptive interval: mean of [k_min:k_max] range
        k_low = min(self.k_min, k)
        return top_k_dists[:, k_low:].mean(dim=1)

    def score(self, patch_feats: torch.Tensor) -> dict:
        """
        Compute anomaly scores for a batch of patch features.
        patch_feats: (B, N_patches, C) — L2-normalised
        Returns dict with 'S_full', 'S_normal', 'S_final' each (B, N_patches)
        """
        B, N, C = patch_feats.shape
        flat = patch_feats.view(B * N, C).to(self.device)

        S_full   = self._knn_score(flat, self.M_full).view(B, N)
        S_normal = self._knn_score(flat, self.M_normal).view(B, N)

        tau = self.tau if self.tau is not None else S_normal.median().item()
        mask = (S_normal <= tau).float()
        S_final = S_full - self.alpha * S_normal * mask

        return {"S_full": S_full, "S_normal": S_normal, "S_final": S_final}
