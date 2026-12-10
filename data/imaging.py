"""Intensity conversions shared by on-the-fly and stored observations.

Q8 tensors remain FP32. Y conversion occurs once, after raw gray quantization.
"""

import numpy as np
import skimage.color as color
import torch


def quantize_gray(gray: torch.Tensor) -> torch.Tensor:
    """Round normalized grayscale to Q8 values with the capture STE."""
    bounded = gray.clamp(0.0, 1.0)
    hard = torch.round(bounded.mul(255.0)).div(255.0)
    return hard.detach() + (bounded - bounded.detach())


def gray_to_ycbcr(gray):
    """[B, 1, H, W] gray in [0, 1] -> uint8-quantized MultiUFPNet YCbCr with an identity STE [B, 3, H, W]."""
    quantized = quantize_gray(gray)
    y = 16.0 / 255.0 + quantized * (219.0 / 255.0)
    chroma = torch.full_like(y, 128.0 / 255.0)
    return torch.cat((y, chroma, chroma), dim=1)


def rgb_to_tensor(rgb):
    """uint8 RGB -> YCbCr float tensor in [0, 1] (MultiUFPNet n_colors=1)."""
    ycbcr = color.rgb2ycbcr(rgb)
    return (
        torch.from_numpy(np.ascontiguousarray(ycbcr.transpose(2, 0, 1)))
        .to(torch.float32)
        .div_(255.0)
    )
