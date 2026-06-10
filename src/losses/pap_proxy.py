"""
Contribution 1: Differentiable pAP Proxy Loss.

Replaces the discrete Average Precision ranking with a differentiable sigmoid approximation,
enabling direct end-to-end optimisation of pixel-level AP.

L_pAP = 1 - AP_proxy(A_map, M_gt)

where the ranking operation is approximated by:
  R_i(s, y) = sum_j [σ((s_j - s_i) / σ_temp) * y_j]  (soft rank of positive samples above s_i)

Following the AP loss of Chen et al., CVPR 2019:
  AP ≈ (1/P) * sum_{i: y_i=1} [P_i * ΔR_i]

Reference: Chen et al., "Towards Accurate One-Stage Object Detection with AP Loss", CVPR 2019.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiablePAPLoss(nn.Module):
    """
    Differentiable pixel-level Average Precision proxy loss.

    Used as auxiliary supervision in Contribution 1:
      L_total = L_distill + λ₁·L_contrastive + λ₂·L_pAP_proxy

    Requires synthetic anomaly masks as weak supervision during training.

    Args:
      sigma_temp : temperature for sigmoid approximation (smaller = sharper)
      delta_rs   : spacing of recall thresholds for AP summation
      max_pixels : maximum pixels to use for (N,N) outer product — subsamples
                   when N > max_pixels to avoid O(N²) memory explosion
    """
    def __init__(self, sigma_temp: float = 0.1, delta_rs: float = 0.01,
                 max_pixels: int = 1024):
        super().__init__()
        self.sigma_temp = sigma_temp
        self.delta_rs   = delta_rs
        self.max_pixels = max_pixels

    def forward(
        self,
        score_map: torch.Tensor,   # (B, 1, H, W) pixel anomaly scores [0, 1]
        mask_gt:   torch.Tensor,   # (B, 1, H, W) binary GT masks {0, 1}
    ) -> torch.Tensor:
        """Returns scalar loss (higher when AP is lower)."""
        B = score_map.shape[0]
        s = score_map.view(B, -1)   # (B, N)
        y = mask_gt.view(B, -1).float()  # (B, N)

        # Subsample if N exceeds max_pixels to avoid O(N²) memory
        N = s.shape[1]
        if N > self.max_pixels:
            idx = torch.randperm(N, device=s.device)[:self.max_pixels]
            s = s[:, idx]
            y = y[:, idx]

        n_pos = y.sum(dim=1).clamp(min=1)   # (B,)
        ap_list = []

        for b in range(B):
            sb = s[b]      # (N_sub,)
            yb = y[b]      # (N_sub,)
            if yb.sum() == 0:
                ap_list.append(torch.tensor(0.0, device=s.device))
                continue

            # Soft rank: for each position i, how many positives rank above it
            # R_i = sum_j [σ((s_j - s_i) / sigma) * y_j]
            # Using vectorised outer operation
            delta_s = (sb.unsqueeze(0) - sb.unsqueeze(1)) / self.sigma_temp  # (N, N)
            soft_above = torch.sigmoid(delta_s) * yb.unsqueeze(1)             # (N, N)
            R = soft_above.sum(dim=0)    # (N,) — soft rank of positives above each pos

            # Precision at each position:
            # TP_i ≈ y_i * (1 + R_i)  — soft count of true positives up to rank i
            # FP_i ≈ (1-y_i) * (1 + n_neg_above_i)
            # Simplified: P_i = R_i / (R_i + FP_i_approx)
            # Use soft counting: total above = sum_j σ((s_j-s_i)/σ)
            total_above = torch.sigmoid(delta_s).sum(dim=0) + 1   # (N,)
            P = (R + yb) / total_above   # soft precision at each position

            # AP = sum_{i: y_i=1} [P_i * (1/n_pos)]
            ap = (P * yb).sum() / n_pos[b]
            ap_list.append(ap)

        ap_tensor = torch.stack(ap_list)
        return 1.0 - ap_tensor.mean()
