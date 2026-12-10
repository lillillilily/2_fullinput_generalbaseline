"""Full-frame shared encoder and binary-pattern predictor."""

import torch
import torch.nn.functional as F
from torch import nn

from diff_capture import geometry as coordinates
from model.archs import blocks, psf_features


class SharedEncoder(nn.Module):
    def __init__(self, width=16, geometry=coordinates.FHD):
        super().__init__()
        self.geometry = geometry
        channels = (width, width * 2, width * 4)
        self.encoders = nn.ModuleList(
            blocks.ConvBlock(a, b)
            for a, b in zip((1, *channels[:-1]), channels)
        )
        self.psf = psf_features.PSFEmbedding(geometry)
        self.kernel_down = nn.ModuleList(
            psf_features.PSFDownsample() for _ in range(2)
        )
        self.kernel_attention = nn.ModuleList(
            blocks.KernelAttention(c, reduction=min(16, c)) for c in channels
        )

    def forward(self, preview, sheet, origins=None, prepared_psf=None):
        if (
            preview.ndim != 4
            or preview.shape[1] != 1
            or len(sheet) != len(preview)
        ):
            raise ValueError(
                "Expected preview [B,1,H,W] and one PSF sheet per sample"
            )
        coordinates.validate_window(
            preview.shape[-2:],
            origins,
            len(preview),
            self.geometry.image_size,
            alignment=8,
        )
        kernel = (
            self.psf(sheet.to(preview), preview.shape[-2:], origins)
            if prepared_psf is None
            else None
        )
        features = []
        x = preview
        for stage, encoder in enumerate(self.encoders):
            x = self.kernel_attention[stage](
                encoder(x),
                kernel,
                prepared=None if prepared_psf is None else prepared_psf[stage],
            )
            features.append(x)
            if stage < 2:
                x = F.avg_pool2d(x, 2)
                if prepared_psf is None:
                    kernel = self.kernel_down[stage](kernel)
        return tuple(features)


class PatternHead(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.middle = blocks.ConvBlock(width * 4, width * 8)
        self.decoders = nn.ModuleList(
            [
                blocks.ConvBlock(width * 12, width * 4),
                blocks.ConvBlock(width * 6, width * 2),
                blocks.ConvBlock(width * 3, width),
            ]
        )
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, features):
        x = self.middle(F.avg_pool2d(features[-1], 2))
        for skip, decoder in zip(reversed(features), self.decoders):
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            x = decoder(torch.cat((x, skip), dim=1))
        return self.head(x)


class FHDPredictor(nn.Module):
    def __init__(self, width=16, geometry=coordinates.FHD):
        super().__init__()
        self.width = width
        self.shared_encoder = SharedEncoder(width, geometry)
        self.pattern_head = PatternHead(width)

    def forward_with_features(
        self, preview, condition, origins=None, prepared_psf=None
    ):
        features = self.shared_encoder(
            preview, condition, origins, prepared_psf
        )
        return self.pattern_head(features), features

    def forward(self, preview, condition, origins=None):
        return self.forward_with_features(preview, condition, origins)[0]

    def config(self):
        return {"width": self.width}

    @torch.no_grad()
    def initialize_spatial_mask(
        self, preview, condition, logit_std=0.1, layout=None
    ):
        # Preserve V5 calibration: zero-DC last conv, random head, median/std gain.
        detail = self.pattern_head.decoders[-1].body[2]
        detail.weight.sub_(detail.weight.mean(dim=(-2, -1), keepdim=True))
        detail.bias.zero_()
        head = self.pattern_head.head
        nn.init.normal_(head.weight, std=0.05)
        head.bias.zero_()
        logits = self(preview, condition)
        if layout is not None:
            logits = layout.unpad(logits)
        interior = logits[..., 8:-8, 8:-8]
        center, spread = interior.median(), interior.std(unbiased=False)
        if not torch.isfinite(spread) or spread <= 1e-12:
            raise RuntimeError("Initial logits have no spatial variation")
        gain = (logit_std / spread).clamp(max=100.0)
        head.weight.mul_(gain)
        head.bias.sub_(center).mul_(gain)
        calibrated = self(preview, condition)
        if layout is not None:
            calibrated = layout.unpad(calibrated)
        return {
            "hard_open_fraction": float((calibrated > 0).float().mean()),
            "logit_std": float(calibrated.std(unbiased=False)),
            "calibration_gain": float(gain),
        }
