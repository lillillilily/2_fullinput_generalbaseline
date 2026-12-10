"""Optional CUDA FP32 pointwise fusion with native LayerNorm reductions.

Channel means, variance and parameter-gradient reductions retain the original
PyTorch implementation. FMA fusion is disabled and division rounds to nearest.
CPU, other dtypes/layouts and missing Triton use the existing implementation.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _square(
        X,
        M,
        OUT,
        T: tl.constexpr,
        S: tl.constexpr,
        C: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < T
        pixel = (i // (C * S)) * S + i % S
        x = tl.load(X + i, valid, other=0.0)
        mean = tl.load(M + pixel, valid, other=0.0)
        delta = x - mean
        tl.store(OUT + i, delta * delta, valid)

    @triton.jit
    def _affine(
        X,
        M,
        D,
        W,
        B,
        Y,
        OUT,
        T: tl.constexpr,
        S: tl.constexpr,
        C: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < T
        pixel = (i // (C * S)) * S + i % S
        channel = (i // S) % C
        x = tl.load(X + i, valid, other=0.0)
        mean = tl.load(M + pixel, valid, other=0.0)
        denom = tl.load(D + pixel, valid, other=1.0)
        weight = tl.load(W + channel, valid, other=0.0)
        bias = tl.load(B + channel, valid, other=0.0)
        normalized = tl.div_rn(x - mean, denom)
        tl.store(Y + i, normalized, valid)
        tl.store(OUT + i, normalized * weight + bias, valid)

    @triton.jit
    def _prepare(
        DY,
        Y,
        W,
        G,
        GY,
        DYY,
        T: tl.constexpr,
        S: tl.constexpr,
        C: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < T
        channel = (i // S) % C
        dy = tl.load(DY + i, valid, other=0.0)
        y = tl.load(Y + i, valid, other=0.0)
        w = tl.load(W + channel, valid, other=0.0)
        g = dy * w
        tl.store(G + i, g, valid)
        tl.store(GY + i, g * y, valid)
        tl.store(DYY + i, dy * y, valid)

    @triton.jit
    def _dx(
        G,
        Y,
        MG,
        MGY,
        INV,
        DX,
        T: tl.constexpr,
        S: tl.constexpr,
        C: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < T
        pixel = (i // (C * S)) * S + i % S
        g = tl.load(G + i, valid, other=0.0)
        y = tl.load(Y + i, valid, other=0.0)
        mg = tl.load(MG + pixel, valid, other=0.0)
        mgy = tl.load(MGY + pixel, valid, other=0.0)
        inv = tl.load(INV + pixel, valid, other=0.0)
        tl.store(DX + i, inv * (g - y * mgy - mg), valid)


class PointwiseLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        n, c, h, w = x.shape
        s = h * w
        t = x.numel()
        mu = x.mean(1, keepdim=True)
        square = torch.empty_like(x)
        _square[(triton.cdiv(t, 256),)](
            x, mu, square, t, s, c, 256, enable_fp_fusion=False
        )
        var = square.mean(1, keepdim=True)
        denom = (var + eps).sqrt()
        y = torch.empty_like(x)
        out = torch.empty_like(x)
        _affine[(triton.cdiv(t, 256),)](
            x,
            mu,
            denom,
            weight,
            bias,
            y,
            out,
            t,
            s,
            c,
            256,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(y, var, weight)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, dy):
        y, var, weight = ctx.saved_tensors
        if not dy.is_contiguous() or torch.is_grad_enabled():
            g = dy * weight.view(1, -1, 1, 1)
            mg = g.mean(1, keepdim=True)
            mgy = (g * y).mean(1, keepdim=True)
            return (
                1.0 / torch.sqrt(var + ctx.eps) * (g - y * mgy - mg),
                (dy * y).sum(3).sum(2).sum(0),
                dy.sum(3).sum(2).sum(0),
                None,
            )
        n, c, h, w = y.shape
        s = h * w
        t = y.numel()
        g = torch.empty_like(y)
        gy = torch.empty_like(y)
        dyy = torch.empty_like(y)
        _prepare[(triton.cdiv(t, 256),)](
            dy, y, weight, g, gy, dyy, t, s, c, 256, enable_fp_fusion=False
        )
        mg = g.mean(1, keepdim=True)
        mgy = gy.mean(1, keepdim=True)
        inv = 1.0 / torch.sqrt(var + ctx.eps)
        dx = torch.empty_like(y)
        _dx[(triton.cdiv(t, 256),)](
            g, y, mg, mgy, inv, dx, t, s, c, 256, enable_fp_fusion=False
        )
        return dx, dyy.sum(3).sum(2).sum(0), dy.sum(3).sum(2).sum(0), None


def supported(x, weight, bias):
    return (
        triton is not None
        and torch.version.hip is None
        and x.ndim == 4
        and x.numel() > 0
        and x.device.type == "cuda"
        and x.dtype == weight.dtype == bias.dtype == torch.float32
        and x.device == weight.device == bias.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and bias.is_contiguous()
    )
