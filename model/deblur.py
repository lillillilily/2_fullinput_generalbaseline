"""Full-anchored, variable-capture restoration with independent mask inputs."""

import torch
import torch.nn.functional as F
from torch import nn

from model import coordinates
from model.archs import blocks, psf_features


class FilteredPixelShuffle(nn.PixelShuffle):
    """Cancel the alternating subpixel gains of a 2x shuffle on flat features."""

    def forward(self, x):
        x = super().forward(x)
        # Two stride-one box averages give the centered [1, 2, 1]/4 filter
        # on each axis. Reflect one pixel to continue the phase at the boundary.
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        x = F.avg_pool2d(x, 2, stride=1)
        return F.avg_pool2d(x, 2, stride=1)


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
        image_channels=3,
        filtered_upsampling=False,
    ):
        super().__init__()
        if width < 16 or deep_blocks < 1:
            raise ValueError("width >= 16 and deep_blocks >= 1 required")
        self.geometry = geometry
        if image_channels not in (1, 3):
            raise ValueError("image_channels must be 1 (sensor G) or 3 (YCbCr)")
        self.image_channels = image_channels
        self.intro = nn.Conv2d(image_channels + 1, width, 3, padding=1)
        self.ending = nn.Conv2d(width, image_channels, 3, padding=1)
        self.psf = psf_features.PSFEmbedding(geometry)
        channels = (width, width * 2, width * 4)
        self._build_encoders(channels, width, deep_blocks)
        self.downs = nn.ModuleList(
            psf_features.Stride2Downsample(c, c * 2) for c in channels
        )
        self.kernel_down = nn.ModuleList(psf_features.PSFDownsample() for _ in range(2))
        self.fusion_blocks = nn.ModuleList(
            blocks.SpatialFusionModule(c) for c in channels
        )
        self.alpha = nn.Parameter(torch.full((3,), float(alpha_init)))
        self.middle_blks = nn.Sequential(blocks.NAFBlock(width * 8))
        self._build_decoder(channels, filtered_upsampling)

    def _build_decoder(self, channels, filtered_upsampling) -> None:
        shuffle = FilteredPixelShuffle if filtered_upsampling else nn.PixelShuffle
        self.ups = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c * 2, c * 4, 1, bias=False), shuffle(2))
            for c in reversed(channels)
        )
        self.decoders = nn.ModuleList(blocks.NAFBlock(c) for c in reversed(channels))

    def forward(
        self,
        full,
        kernel,
        captures=None,
        masks=None,
        origins=None,
        prepared_psf=None,
    ):
        x, kernel_features, batch, streams = self._encode_inputs(
            full, kernel, captures, masks, origins, prepared_psf
        )
        prepared0, prepared1, prepared2 = (
            (None, None, None) if prepared_psf is None else prepared_psf
        )

        # Keep independent observation streams through all three early stages.
        x0 = self.encoders[0](
            x, kernel_features, num_streams=streams, prepared=prepared0
        )
        skip0 = self._fuse(x0, batch, streams, self.fusion_blocks[0], self.alpha[0])

        k1 = self.kernel_down[0](kernel_features) if prepared_psf is None else None
        x1 = self.encoders[1](
            self.downs[0](x0), k1, num_streams=streams, prepared=prepared1
        )
        skip1 = self._fuse(x1, batch, streams, self.fusion_blocks[1], self.alpha[1])

        k2 = self.kernel_down[1](k1) if prepared_psf is None else None
        x2 = self.encoders[2](
            self.downs[1](x1), k2, num_streams=streams, prepared=prepared2
        )
        skip2 = self._fuse(x2, batch, streams, self.fusion_blocks[2], self.alpha[2])

        # Only the last fusion enters the single-stream deep trunk.
        x = self.middle_blks(self.encoders[3](self.downs[2](skip2)))
        x = self.decoders[0](self.ups[0](x) + skip2)
        x = self.decoders[1](self.ups[1](x) + skip1)
        x = self.decoders[2](self.ups[2](x) + skip0)
        return self.ending(x)

    def _prepare_inputs(self, full, kernel, captures, masks, origins):
        """Stack [B,1+N,4,H,W] and validate physical PSF/crop geometry."""
        batch, _, height, width = full.shape
        inputs = torch.cat((full, torch.ones_like(full[:, :1])), dim=1)[:, None]
        if (captures is None) != (masks is None):
            raise ValueError("captures and masks must be provided together")
        if captures is not None:
            inputs = torch.cat(
                (inputs, torch.cat((captures, masks.to(full)), dim=2)), dim=1
            )
        if kernel.ndim != 4 or len(kernel) != batch:
            raise ValueError("Expected one complete PSF per sample")
        # Validate even when inference uses prepared PSF features.
        compact = kernel.shape[1:] == (625, *self.geometry.grid_size)
        if not compact and kernel.shape[1:] != (1, *self.geometry.sheet_size):
            raise ValueError("PSF shape does not match selected geometry")
        coordinates.validate_window(
            (height, width), origins, batch, self.geometry.image_size, alignment=8
        )
        if (
            origins is not None
            and origins.device.type != "meta"
            and bool((origins % 4 != 0).any())
        ):
            raise ValueError("Restoration origins must align to the 1/4 feature grid")
        return inputs

    @staticmethod
    def _fuse(x, batch, streams, fusion, alpha):
        features = x.reshape(batch, streams, *x.shape[1:])
        anchor = features[:, 0]
        if streams == 1:
            return anchor
        # Batch all Full/extra pairs through the same SFM instead of looping
        # over captures. SFM has no batch-coupled layers, so this is equivalent.
        extras = features[:, 1:].reshape(-1, *x.shape[1:])
        anchors = anchor[:, None].expand(-1, streams - 1, -1, -1, -1)
        delta = fusion(anchors.reshape_as(extras), extras)
        delta = delta.reshape(batch, streams - 1, *x.shape[1:]).mean(dim=1)
        return anchor + alpha * delta

    def _build_encoders(self, channels, width, deep_blocks) -> None:
        self.encoders = nn.ModuleList(
            [
                *(blocks.NAFBlockKernel(c) for c in channels),
                nn.Sequential(
                    *(blocks.NAFBlock(width * 8) for _ in range(deep_blocks))
                ),
            ]
        )

    def _encode_inputs(self, full, kernel, captures, masks, origins, prepared_psf):
        batch, _, height, width = full.shape
        inputs = self._prepare_inputs(full, kernel, captures, masks, origins)
        streams = inputs.shape[1]
        x = self.intro(inputs.reshape(batch * streams, self.image_channels + 1, height, width))
        kernel_features = (
            self.psf(kernel.to(x), (height, width), origins)
            if prepared_psf is None
            else None
        )
        return x, kernel_features, batch, streams
