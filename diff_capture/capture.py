"""Preview and complementary coded capture formation."""

import torch
import torch.nn.functional as F
from torch import nn

from data import imaging
from diff_capture import psf, spatial_blur


class CaptureSimulator(nn.Module):
    """Explicit complementary masks; Q8 forward matches saved-file replay exactly."""

    def __init__(self, bank: psf.PSFBank):
        super().__init__()
        self.psf = spatial_blur.SpatialBlur(bank)

    def forward(
        self, context, origins, psf_ids=None, masks=None, origins_cpu=None
    ):
        if masks is None or psf_ids is None:
            raise ValueError("Explicit masks and PSF IDs are required")
        b = context.shape[0]
        origins = origins.to(device=context.device, dtype=torch.long)
        psf_ids = psf_ids.to(device=context.device, dtype=torch.long)
        masked = context[:, None] * masks.to(context.dtype)
        blur = self.psf(
            masked.reshape(b * 2, *masked.shape[2:]),
            origins.repeat_interleave(2, dim=0),
            psf_ids.repeat_interleave(2),
            origins_cpu=(
                None
                if origins_cpu is None
                else origins_cpu.repeat_interleave(2, dim=0)
            ),
        )
        h, w = blur.shape[-2:]
        captures = imaging.gray_to_ycbcr(blur).reshape(b, 2, 3, h, w)
        return captures, self.psf.condition(psf_ids), psf_ids

    @torch.no_grad()
    def make_preview(self, full_gray, psf_ids):
        """Return full-frame FP32 Q8 grayscale, detached from autograd."""
        origins = torch.zeros(
            (len(full_gray), 2), dtype=torch.long, device="cpu"
        )
        context = F.pad(full_gray, (psf.RADIUS,) * 4, mode="reflect")
        blurred = self.psf(context, origins, psf_ids)
        return imaging.quantize_gray(blurred)


def crop_pair(mask, origins, size, radius=12):
    """
    Full [B,1,H,W] mask
        ->
    complementary [B,2,1,h+2r,w+2r] halo crop.

    origins refer to the clean output region,
    matching the existing capture simulator.
    """
    if (
        mask.ndim != 4
        or mask.shape[1] != 1
        or tuple(origins.shape) != (len(mask), 2)
    ):
        raise ValueError("Expected full mask [B,1,H,W] and origins [B,2]")

    padded = F.pad(mask, (radius,) * 4, mode="reflect")[:, 0]
    batch, _, map_width = padded.shape
    rows = (
        origins[:, 0, None, None]
        + torch.arange(size[0], device=mask.device)[None, :, None]
    )
    cols = (
        origins[:, 1, None, None]
        + torch.arange(size[1], device=mask.device)[None, None, :]
    )
    index = (rows * map_width + cols).reshape(batch, -1)
    cropped = torch.gather(padded.reshape(batch, -1), 1, index).reshape(
        batch, 1, *size
    )
    return torch.stack((cropped, 1 - cropped), dim=1)
