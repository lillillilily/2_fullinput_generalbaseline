"""Shared convolution, normalization, NAF and PSF attention blocks."""

import torch
import torch.nn as nn

from model.archs.arch_util import LayerNorm2d


class ConvBlock(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(incoming, outgoing, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(outgoing, outgoing, 3, padding=1),
            nn.LeakyReLU(0.1),
        )

    def forward(self, x):
        return self.body(x)


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(c, dw_channel, kernel_size=1)
        self.conv2 = nn.Conv2d(
            dw_channel, dw_channel, kernel_size=3, padding=1, groups=dw_channel
        )
        self.conv3 = nn.Conv2d(dw_channel // 2, c, kernel_size=1)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, kernel_size=1),
        )
        self.sg = SimpleGate()

        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel, kernel_size=1)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, kernel_size=1)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def body(self, inp, x):
        x = self.norm1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma

    def forward(self, inp):
        return self.body(inp, inp)


class KernelAttention(nn.Module):
    """KAM: modulate image features with PSF features."""

    def __init__(self, ch, reduction=16):
        super().__init__()
        self.conv_1 = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.GELU())
        self.conv_kernel = nn.Sequential(
            nn.Conv2d(64, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
        )
        self.conv_2 = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 3, padding=1), nn.Sigmoid()
        )
        self.channel_att = nn.Sequential(
            nn.Conv2d(ch, ch // reduction, 1),
            nn.ReLU(),
            nn.Conv2d(ch // reduction, ch, 1),
            nn.Sigmoid(),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

    def prepare_kernel(self, kernel):
        """Image-independent PSF branch, reusable for fixed-PSF inference."""
        k = self.conv_kernel(kernel)
        return k, self.avg_pool(k)

    def forward(self, x_in, kernel, num_streams=1, prepared=None):
        x = self.conv_1(x_in)
        # both streams of a sample share the PSF, so its features are computed once
        if prepared is not None and (self.training or torch.is_grad_enabled()):
            raise RuntimeError("Prepared PSF features are inference-only")
        k, k_avg = self.prepare_kernel(kernel) if prepared is None else prepared
        if num_streams != 1:
            k = k.repeat_interleave(num_streams, dim=0)
            k_avg = k_avg.repeat_interleave(num_streams, dim=0)

        spatial_att = self.conv_2(torch.cat([x, k], dim=1))
        channel_att = self.channel_att(self.avg_pool(x) + k_avg)
        return x * (spatial_att * channel_att) + x_in


class NAFBlockKernel(NAFBlock):
    def __init__(self, c):
        super().__init__(c)
        self.kernel_attention = KernelAttention(
            c
        )  # (sic) name is part of the checkpoint keys

    def forward(self, inp, kernel, num_streams=1, prepared=None):
        return self.body(
            inp, self.kernel_attention(inp, kernel, num_streams, prepared)
        )


class SpatialFusionModule(nn.Module):
    """Paper SFM: concat, 7x7 DWConv, GELU, residual, and 1x1 PWConv."""

    def __init__(self, channels):
        super().__init__()
        merged_channels = 2 * channels
        self.depthwise = nn.Conv2d(
            merged_channels,
            merged_channels,
            kernel_size=7,
            padding=3,
            groups=merged_channels,
        )
        self.activation = nn.GELU()
        self.pointwise = nn.Conv2d(
            merged_channels,
            channels,
            kernel_size=1,
        )

    def forward(self, feature_0, feature_1):
        if feature_0.shape != feature_1.shape:
            raise ValueError(
                "Fusion inputs must have identical shapes, got "
                f"{tuple(feature_0.shape)} and {tuple(feature_1.shape)}"
            )
        merged = torch.cat((feature_0, feature_1), dim=1)
        refined = merged + self.activation(self.depthwise(merged))
        return self.pointwise(refined)
