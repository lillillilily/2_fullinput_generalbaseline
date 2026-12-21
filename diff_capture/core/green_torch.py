"""Differentiable panel-code to native-green detector output for the 1125 setup."""
from pathlib import Path

import numpy as np
import rawpy
import torch
import torch.nn.functional as F
from torch import nn

from .torch_model import PointwiseCapture

ROOT = Path(__file__).resolve().parents[1] / "assets"


class GreenCapture(nn.Module):
    def __init__(self, *, golden_pos=None, black=None, chunk_sources=4096):
        super().__init__()
        self.panel = PointwiseCapture.from_directory(ROOT / "model", chunk_sources=chunk_sources)
        config = self.panel.config
        self.sensor_shape = tuple(config["camera_shape_hw"])
        self.shape = tuple(config["logical_shape_hw"])
        with rawpy.imread(str(black or ROOT / "calibration/black.nef")) as raw:
            native_dark = raw.raw_image_visible
            labels = [raw.color_desc[int(i):int(i)+1] for i in raw.raw_colors_visible[:2,:2].ravel()]
            if labels != [b"R", b"G", b"G", b"B"] or native_dark.shape != self.sensor_shape:
                raise ValueError("Dark reference must match the calibrated 1125 visible Bayer sensor")
            # Model and black include the same metadata pedestal, which cancels in subtraction.
            dark = native_dark.copy()
        xy = np.fromfile(golden_pos or ROOT / "calibration/GoldenPos_0.DAT", "<f4").reshape(*self.shape, 2)
        if not np.isfinite(xy).all():
            raise ValueError("Expected finite GoldenPos coordinates")
        x, y = np.rint(xy).astype(np.int64).transpose(2, 0, 1)
        height, width = self.sensor_shape
        if x.min() < 6 or x.max()+6 >= width or y.min() < 6 or y.max()+6 >= height:
            raise ValueError("Each GoldenPos 13x13 window must fit in the visible sensor")
        # Keep one extra Bayer sample around all 13x13 windows for interpolation.
        x0, y0 = max(0, int(x.min())-7), max(0, int(y.min())-7)
        x1, y1 = min(width, int(x.max())+8), min(height, int(y.max())+8)
        self.crop = (slice(y0,y1), slice(x0,x1))
        self.register_buffer("dark", torch.tensor(dark[self.crop].astype(np.float32)))
        mask = (np.arange(y0,y1)[:,None] + np.arange(x0,x1)[None,:]) % 2 == 1
        self.register_buffer("green_mask", torch.from_numpy(mask))
        kernel = torch.tensor([[0,1,0],[1,0,1],[0,1,0]], dtype=torch.float32)[None,None]
        self.register_buffer("kernel", kernel)
        count = F.conv2d(self.green_mask[None,None].float(), kernel, padding=1)
        self.register_buffer("count", count.clamp_min(1))
        pooled_width = x1 - x0 - 12
        index = (y-y0-6)*pooled_width + (x-x0-6)
        self.register_buffer("indices", torch.from_numpy(index.ravel()))

    def forward_raw(self, raw, *, tiff_round=False):
        """Map [B,1,4040,6064] absolute Bayer DN. Round only for TIFF parity checks."""
        if raw.ndim != 4 or raw.shape[1] != 1 or tuple(raw.shape[2:]) != self.sensor_shape:
            raise ValueError("Expected [B,1,Hsensor,Wsensor]")
        signal = raw[..., self.crop[0], self.crop[1]] - self.dark
        measured = signal * self.green_mask
        interpolated = F.conv2d(measured, self.kernel, padding=1) / self.count
        green = torch.where(self.green_mask, measured, interpolated).clamp(0, 65535)
        if tiff_round:
            green = green.round()
        pooled = F.avg_pool2d(F.avg_pool2d(green, (1,13), stride=1), (13,1), stride=1)
        return pooled.flatten(2).index_select(2, self.indices).reshape(raw.shape[0], 1, *self.shape)

    def forward(self, codes, *, tiff_round=False):
        return self.forward_raw(self.panel(codes), tiff_round=tiff_round)

    def forward_binary(self, soft_mask):
        """Threshold at 0.5 for the forward value; approximate binary/LUT gradient."""
        return self.forward_raw(self.panel.binary_raw(soft_mask))
