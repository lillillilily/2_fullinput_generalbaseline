"""Pure restoration objective; no loading, logging or optimizer operations."""

import torch
import torch.nn.functional as F


def compute_loss(restored: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Existing unclamped Y-MSE: restored [B,3,H,W], target [B,1,H,W]."""
    return F.mse_loss(restored[:, :1], target)
