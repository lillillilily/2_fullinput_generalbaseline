"""Preserved full-frame, unclamped Y metrics and per-image aggregation."""

import numpy as np
import torch.nn.functional as F
from skimage import metrics as image_metrics


def metrics(restored, target):
    """Return MSE, PSNR and SSIM on unclamped FP32 Y images [H,W]."""
    mse = F.mse_loss(restored, target).item()
    psnr = 100.0 if mse == 0 else float(-10 * np.log10(mse))

    ssim = float(
        image_metrics.structural_similarity(
            restored.cpu().numpy(),
            target.cpu().numpy(),
            data_range=1.0,
        )
    )

    return mse, psnr, ssim


def summary(rows):
    if not rows:
        return dict(count=0)
    return dict(
        count=len(rows),
        **{
            k: float(np.mean([r[k] for r in rows]))
            for k in ("mse_y", "psnr_y", "ssim_y")
        },
    )
