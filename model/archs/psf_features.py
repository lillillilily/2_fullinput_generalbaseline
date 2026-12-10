"""Learned PSF features for KAM; independent of optical convolution."""

import torch
import torch.nn.functional as F
from torch import nn

from diff_capture import geometry as coordinates


def psf_field(embedding, size, origins=None, geometry=coordinates.FHD):
    """Sample learned PSF features at absolute pixels, including crop offsets.

    Direct four-corner sampling avoids allocating a full field for a crop and
    gives identical interpolation weights for full-frame and crop forwards.
    Coordinates, products and accumulation use at least FP32 under mixed
    precision; only the completed field is cast back to the input dtype.
    Training uses a separable backward while retaining this exact forward.
    """
    b, channels, rows, cols = embedding.shape
    if (rows, cols) != geometry.grid_size:
        raise ValueError(
            f"PSF embedding grid does not match {geometry.method} nodes"
        )
    coordinates.validate_window(size, origins, b, geometry.image_size)
    if origins is None:
        origins = torch.zeros((b, 2), dtype=torch.long, device=embedding.device)
    else:
        origins = origins.to(embedding.device)
    y = coordinates.node_axis(
        size[0], origins[:, 0, None], 0, geometry, embedding.device
    )
    x = coordinates.node_axis(
        size[1], origins[:, 1, None], 1, geometry, embedding.device
    )
    iy = y.floor().long().clamp(max=rows - 2)
    ix = x.floor().long().clamp(max=cols - 2)
    fy, fx = y - iy, x - ix
    if torch.is_grad_enabled() and embedding.requires_grad:
        return _PSFField.apply(embedding, iy, ix, fy, fx)
    return _sample_field(embedding, iy, ix, fy, fx)


def _sample_field(embedding, iy, ix, fy, fx):
    """Keep the original four products and summation order exactly."""
    work = (
        embedding.float()
        if embedding.dtype in (torch.float16, torch.bfloat16)
        else embedding
    )
    b, channels, rows, cols = embedding.shape
    size = (iy.shape[1], ix.shape[1])
    flat = work.flatten(2)
    output = None
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            index = (
                (iy + dy)[:, :, None] * cols + (ix + dx)[:, None, :]
            ).flatten(1)
            values = flat.gather(2, index[:, None].expand(-1, channels, -1))
            values = values.reshape(b, channels, *size)
            weight = (wy[:, :, None] * wx[:, None, :]).to(work.dtype)
            term = values * weight[:, None]
            output = term if output is None else output + term
    return output.to(embedding.dtype)


class _PSFField(torch.autograd.Function):
    """Original forward with a separable bilinear adjoint.

    Accumulate rows first, then columns, rather than scattering every pixel
    directly into a tiny node grid. No learned values are cached or detached.
    FP32 reduction order differs from the native gather backward.
    """

    @staticmethod
    def forward(ctx, embedding, iy, ix, fy, fx):
        ctx.save_for_backward(iy, ix, fy, fx)
        ctx.shape = embedding.shape
        ctx.dtype = embedding.dtype
        return _sample_field(embedding, iy, ix, fy, fx)

    @staticmethod
    def backward(ctx, grad_output):
        iy, ix, fy, fx = ctx.saved_tensors
        b, channels, rows, cols = ctx.shape
        width = grad_output.shape[-1]
        grad_output = (
            grad_output.float()
            if grad_output.dtype in (torch.float16, torch.bfloat16)
            else grad_output
        )
        horizontal = grad_output.new_zeros((b, channels, rows, width))
        index = iy[:, None, :, None].expand(-1, channels, -1, width)
        horizontal.scatter_add_(
            2, index, grad_output * (1 - fy[:, None, :, None])
        )
        horizontal.scatter_add_(
            2, index + 1, grad_output * fy[:, None, :, None]
        )
        gradient = grad_output.new_zeros((b, channels, rows, cols))
        index = ix[:, None, None, :].expand(-1, channels, rows, -1)
        gradient.scatter_add_(3, index, horizontal * (1 - fx[:, None, None, :]))
        gradient.scatter_add_(3, index + 1, horizontal * fx[:, None, None, :])
        return gradient.to(ctx.dtype), None, None, None, None


def extract_psf_cells(sheet, geometry=coordinates.FHD):
    """Packed PSF sheet -> [B,4096,rows,cols], independent of image resolution."""
    if (
        sheet.ndim != 4
        or sheet.shape[1] != 1
        or tuple(sheet.shape[-2:]) != geometry.sheet_size
    ):
        raise ValueError(
            f"Expected PSF sheet [B,1,{geometry.sheet_size[0]},{geometry.sheet_size[1]}]; "
            f"selected method={geometry.method}; legacy/Zemax and measured sheets are not interchangeable"
        )
    b = len(sheet)
    r, c = geometry.grid_size
    s = geometry.cell_size
    return (
        sheet.reshape(b, 1, r, s, c, s)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(b, s * s, r, c)
    )


class PSFEmbedding(nn.Module):
    def __init__(self, geometry=coordinates.FHD):
        super().__init__()
        self.geometry = geometry
        self.projection = nn.Conv2d(geometry.cell_size**2, 64, 1)

    def forward(self, sheet, size, origins=None):
        if (sheet.ndim == 4 and sheet.shape[1] == 625
            and tuple(sheet.shape[-2:]) == self.geometry.grid_size):
            # Equivalent to a zero-filled 64x64 cell with its 25x25 kernel
            # at [20:45,20:45], without allocating 4096 channels per node.
            weight = self.projection.weight.reshape(64,64,64)
            weight = weight[:,20:45,20:45].reshape(64,625,1,1)
            nodes = F.conv2d(sheet,weight,self.projection.bias)
        else:
            nodes = self.projection(extract_psf_cells(sheet, self.geometry))
        return psf_field(nodes, size, origins, self.geometry)


class Stride2Downsample(nn.Conv2d):
    """Same non-overlapping 2x2 convolution, with a dense backward.

    Parameters, initialization and checkpoint keys match Conv2d(in, out, 2, 2).
    FP32 accumulation order can differ from the native stride-2 kernel.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, 2, 2)

    def forward(self, x):
        # Preserve Conv2d's floor behavior for odd-sized direct callers.
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            return super().forward(x)
        return F.conv2d(
            F.pixel_unshuffle(x, 2),
            self.weight.reshape(self.out_channels, self.in_channels * 4, 1, 1),
            self.bias,
        )


class PSFDownsample(Stride2Downsample):
    """64-channel specialization shared by Predictor and Deblur."""

    def __init__(self):
        super().__init__(64, 64)
