"""Knowledge distillation losses used across KD-based methods."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineDistillationLoss(nn.Module):
    """
    L_SD = (1/n_groups) * sum_i [1 - cos(F_T_i, F_SD_i)]
    Groups consecutive layers and computes cosine similarity between teacher/student features.
    """
    def __init__(self, group_size: int = 4, n_groups: int = 2):
        super().__init__()
        self.group_size = group_size
        self.n_groups   = n_groups

    def _group(self, features, group_size, n_groups):
        grouped = []
        for i in range(n_groups):
            group = features[i * group_size : (i+1) * group_size]
            avg   = torch.stack(group, dim=0).mean(dim=0)
            grouped.append(avg)
        return grouped

    def forward(self, teacher_feats: list, student_feats: list) -> torch.Tensor:
        t_groups = self._group(teacher_feats, self.group_size, self.n_groups)
        s_groups = self._group(student_feats, self.group_size, self.n_groups)
        loss = 0.0
        for tg, sg in zip(t_groups, s_groups):
            tg = tg.reshape(tg.shape[0], -1)
            sg = sg.reshape(sg.shape[0], -1)
            loss = loss + (1 - F.cosine_similarity(tg, sg, dim=-1)).mean()
        return loss / self.n_groups


class ClassTokenDistillationLoss(nn.Module):
    """
    L_SE = (1/m) * sum_j ||CLS_T_j - CLS_SE_j||^2
    MSE between class tokens at each layer.
    """
    def forward(self, teacher_cls: list, student_cls: list) -> torch.Tensor:
        m    = len(teacher_cls)
        loss = 0.0
        for t, s in zip(teacher_cls, student_cls):
            loss = loss + F.mse_loss(s, t)
        return loss / m
