"""
Contribution 2: Variational Information Bottleneck (VIB) Regularizer.

Applies VIB to the student network's intermediate representation:
  min  I(z; x_anom)  −  β · I(z; x_normal)

Implemented via KL-divergence:
  KL[q(z|x) || p(z)]  where p(z) = N(0, I)

For normal samples: maximise mutual information with normal patterns
For pseudo-anomalous samples: minimise mutual information (compress anomaly info)

Integration into training:
  L_total = L_distill + λ_VIB * L_VIB

L_VIB = KL_anom - β * (-KL_normal)   [for normal/anom sample pairs]
      = KL_anom + β * KL_normal       [minimize compression of normal info,
                                        maximize compression of anomaly info]
"""
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class VIBRegularizer(nn.Module):
    """
    VIB regularizer on student feature representations.

    Adds a stochastic bottleneck after a chosen intermediate layer:
      - Parameterises q(z|x) = N(μ(x), σ²(x)) via two projection heads
      - Samples z ~ q(z|x) during training (reparameterisation trick)
      - Computes KL[q(z|x) || N(0,I)]

    Args:
      in_dim : dimension of input feature vector
      z_dim  : bottleneck dimension
      beta   : weight for normal-sample MI preservation
    """
    def __init__(self, in_dim: int, z_dim: int, beta: float = 0.5):
        super().__init__()
        self.beta    = beta
        self.mu_head = nn.Linear(in_dim, z_dim)
        self.lv_head = nn.Linear(in_dim, z_dim)  # log-variance

    def reparameterise(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def kl_divergence(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """KL[N(μ,σ²) || N(0,I)] per sample."""
        return -0.5 * (1 + log_var - mu.pow(2) - log_var.exp()).sum(dim=-1)

    def forward(
        self,
        feat_normal: torch.Tensor,         # (B_n, D) student features for normal samples
        feat_anomaly: Optional[torch.Tensor] = None,  # (B_a, D) for pseudo-anomalous
    ) -> tuple:
        """
        Returns:
          z_normal  : (B_n, z_dim) reparameterised samples
          vib_loss  : scalar VIB regularisation loss
        """
        mu_n   = self.mu_head(feat_normal)
        lv_n   = self.lv_head(feat_normal)
        z_n    = self.reparameterise(mu_n, lv_n)
        kl_n   = self.kl_divergence(mu_n, lv_n).mean()

        if feat_anomaly is not None and feat_anomaly.shape[0] > 0:
            mu_a  = self.mu_head(feat_anomaly)
            lv_a  = self.lv_head(feat_anomaly)
            kl_a  = self.kl_divergence(mu_a, lv_a).mean()
            # Anomalies: push KL high (compress anomaly info)
            # Normal:    keep KL moderate (preserve normal info through β weighting)
            vib_loss = kl_a - self.beta * (-kl_n)
        else:
            # When no anomaly samples: standard VIB on normal features
            vib_loss = kl_n

        return z_n, vib_loss
