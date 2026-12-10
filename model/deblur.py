"""Full-anchored, variable-capture restoration with independent mask inputs."""

import torch
from torch import nn

from diff_capture import geometry as coordinates
from model.archs import blocks, psf_features


class FullAnchoredDeblur(nn.Module):
    """Shared early encoder; Full-anchored skips and one unchanged deep trunk.

    Full and each extra observation receive their own image+mask input.
    No preview projections, post-fusion mask injection, image residual or clamp.
    Spatial padding/unpadding remains the caller's responsibility.
    """

    def __init__(
        self,
        width=64,
        deep_blocks=28,
        geometry=coordinates.FHD,
        alpha_init=0.0,
    ):
        super().__init__()
        if width < 16 or deep_blocks < 1:
            raise ValueError("width >= 16 and deep_blocks >= 1 required")
        self.geometry = geometry
        self.intro = nn.Conv2d(4, width, 3, padding=1)
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        self.psf = psf_features.PSFEmbedding(geometry)
        channels = (width, width * 2, width * 4)
        self.encoders = nn.ModuleList(
            [
                *(blocks.NAFBlockKernel(c) for c in channels),
                nn.Sequential(
                    *(blocks.NAFBlock(width * 8) for _ in range(deep_blocks))
                ),
            ]
        )
        self.downs = nn.ModuleList(
            psf_features.Stride2Downsample(c, c * 2) for c in channels
        )
        self.kernel_down = nn.ModuleList(
            psf_features.PSFDownsample() for _ in range(2)
        )
        self.fusion_blocks = nn.ModuleList(
            blocks.SpatialFusionModule(c) for c in channels
        )
        self.alpha = nn.Parameter(torch.full((3,), float(alpha_init)))
        self.middle_blks = nn.Sequential(blocks.NAFBlock(width * 8))
        self.ups = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(c * 2, c * 4, 1, bias=False), nn.PixelShuffle(2)
            )
            for c in reversed(channels)
        )
        self.decoders = nn.ModuleList(
            blocks.NAFBlock(c) for c in reversed(channels)
        )

    def forward(
        self,
        full,
        kernel,
        captures=None,
        masks=None,
        origins=None,
        prepared_psf=None,
    ):
        if full.ndim != 4 or full.shape[1] != 3:
            raise ValueError("full must be [B,3,H,W]")
        b, _, h, w = full.shape
        if (captures is None) != (masks is None):
            raise ValueError("captures and masks must be provided together")
        inputs = torch.cat((full, torch.ones_like(full[:, :1])), dim=1)[:, None]
        if captures is not None:
            if captures.ndim != 5:
                raise ValueError("captures must be [B,N,3,H,W]")
            n = captures.shape[1]
            if captures.shape != (b, n, 3, h, w):
                raise ValueError("capture shape mismatch")
            if masks.shape != (b, n, 1, h, w):
                raise ValueError("mask shape mismatch")
            if captures.device != full.device or captures.dtype != full.dtype:
                raise ValueError("captures must match full device and dtype")
            inputs = torch.cat(
                (inputs, torch.cat((captures, masks.to(full)), dim=2)), dim=1
            )
        if kernel.ndim != 4 or len(kernel) != b:
            raise ValueError("Expected one complete PSF per sample")
        # Validate even when inference uses prepared PSF features.
        compact = kernel.shape[1:] == (625, *self.geometry.grid_size)
        if not compact and kernel.shape[1:] != (1, *self.geometry.sheet_size):
            raise ValueError("PSF shape does not match selected geometry")
        coordinates.validate_window(
            (h, w), origins, b, self.geometry.image_size, alignment=8
        )
        if (
            origins is not None
            and origins.device.type != "meta"
            and bool((origins % 4 != 0).any())
        ):
            raise ValueError(
                "Restoration origins must align to the 1/4 feature grid"
            )
        if prepared_psf is not None and len(prepared_psf) != 3:
            raise ValueError("Expected three prepared PSF scales")
        s = inputs.shape[1]
        x = self.intro(inputs.reshape(b * s, 4, h, w))
        k = (
            self.psf(kernel.to(x), (h, w), origins)
            if prepared_psf is None
            else None
        )
        skips = []
        for stage in range(3):
            x = self.encoders[stage](
                x,
                k,
                num_streams=s,
                prepared=None if prepared_psf is None else prepared_psf[stage],
            )
            streams = x.reshape(b, s, *x.shape[1:])
            anchor = streams[:, 0]
            fused = anchor
            if s > 1:
                delta = torch.stack(
                    [
                        self.fusion_blocks[stage](anchor, streams[:, i])
                        for i in range(1, s)
                    ],
                    dim=1,
                ).mean(dim=1)
                fused = anchor + self.alpha[stage] * delta
            skips.append(fused)
            x = self.downs[stage](x if stage < 2 else fused)
            if stage < 2 and prepared_psf is None:
                k = self.kernel_down[stage](k)
        x = self.middle_blks(self.encoders[3](x))
        for decoder, up, skip in zip(self.decoders, self.ups, reversed(skips)):
            x = decoder(up(x) + skip)
        return self.ending(x)
