import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.18, gamma=1.5, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets, mask=None):
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        focal_term = (1.0 - p_t).pow(self.gamma)
        loss = alpha_t * focal_term * bce_loss

        if mask is not None:
            loss = loss * mask.float()
            if self.reduction == "mean":
                return loss.sum() / (mask.sum() + 1e-8)
        return loss.mean()

