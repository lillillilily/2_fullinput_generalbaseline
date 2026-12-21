"""Differentiable, fixed-geometry measured response operator (optional PyTorch).

Input: [B,1,540,960] panel codes in 0..255. Output: [B,1,H,W] Bayer DN.
Calibration is frozen. Gradients are with respect to codes, not measured assets.
"""
import copy
import numpy as np
import torch
from torch import nn

from .raw_model import load_raw_model, radiometry_gamma
from .raw_pointwise import SCHEMA, validate_no_loading


def _chunk(responses, anchors, radius, roi, start, stop):
    x0, y0, width, height = roi
    offsets = torch.arange(-radius, radius + 1, device=anchors.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
    centres = anchors[start:stop]
    xx = centres[:, 0, None] + dx.flatten()
    yy = centres[:, 1, None] + dy.flatten()
    valid = (xx >= x0) & (xx < x0 + width) & (yy >= y0) & (yy < y0 + height)
    indices = ((yy - y0) * width + xx - x0).clamp(0, width * height - 1)
    values = responses[start:stop].flatten(1)
    return indices, torch.where(valid, values, 0)


class _Splat(torch.autograd.Function):
    """Chunked linear map with its exact transpose; no saved per-source graph."""
    @staticmethod
    def forward(ctx, weights, responses, anchors, radius, roi, chunk):
        ctx.save_for_backward(responses, anchors)
        ctx.settings = radius, roi, chunk
        out = weights.new_zeros((weights.shape[0], roi[2] * roi[3]))
        for start in range(0, weights.shape[1], chunk):
            stop = min(start + chunk, weights.shape[1])
            indices, values = _chunk(responses, anchors, radius, roi, start, stop)
            for b in range(weights.shape[0]):
                out[b].scatter_add_(0, indices.flatten(), (weights[b, start:stop, None] * values).flatten())
        return out

    @staticmethod
    def backward(ctx, grad_output):
        responses, anchors = ctx.saved_tensors
        radius, roi, chunk = ctx.settings
        pieces = []
        for start in range(0, responses.shape[0], chunk):
            stop = min(start + chunk, responses.shape[0])
            indices, values = _chunk(responses, anchors, radius, roi, start, stop)
            pieces.append((grad_output[:, indices] * values).sum(-1))
        return torch.cat(pieces, dim=1), None, None, None, None, None


class PointwiseCapture(nn.Module):
    """Frozen measured response + gamma-2.2-axis display LUT, without loading gain.

    Use ``from_directory`` once, then ``.to(device)``. Float32/float64 only;
    disable autocast for this physical DN operator. ROI is sensor (x,y,w,h).
    No additional noise is sampled; fluctuations in measured assets remain.
    """
    def __init__(self, bank, metadata, background, *, roi=None, chunk_sources=2048):
        super().__init__()
        if metadata.get('schema') != SCHEMA:
            raise ValueError('Only measured pointwise models are supported')
        self.config = copy.deepcopy(metadata['config'])
        cfg = self.config
        validate_no_loading(cfg)
        h, w = cfg['camera_shape_hw']
        self.roi = tuple(roi) if roi is not None else (0, 0, w, h)
        if len(self.roi) != 4 or any(type(v) is not int for v in self.roi):
            raise ValueError('ROI must be integer (x,y,width,height)')
        x, y, rw, rh = self.roi
        if min(x, y) < 0 or min(rw, rh) <= 0 or x+rw > w or y+rh > h:
            raise ValueError('ROI outside sensor')
        if type(chunk_sources) is not int or chunk_sources <= 0:
            raise ValueError('chunk_sources must be a positive integer')
        self.chunk_sources = chunk_sources
        def buffer(name, value, dtype=torch.float32):
            self.register_buffer(name, torch.tensor(np.array(value, copy=True), dtype=dtype))
        response = np.asarray(bank.responses)
        if not np.isfinite(response).all():
            raise ValueError('Nonfinite measured responses need an explicit validity policy')
        buffer('responses', response.reshape(-1, *response.shape[-2:]))
        buffer('anchors', bank.anchors.reshape(-1, 2), torch.int64)
        buffer('background', np.asarray(background)[y:y+rh, x:x+rw])
        lut = cfg['radiometry']
        codes, values = np.asarray(lut['codes']), np.asarray(lut['values'])
        if len(codes) < 2 or codes.shape != values.shape or not np.isfinite([codes, values]).all() or np.any(np.diff(codes) <= 0) or np.any(np.diff(values) < 0) or np.any(values < 0):
            raise ValueError('Invalid radiometry LUT')
        buffer('lut_codes', codes)
        buffer('lut_values', values)
        self.input_gamma = radiometry_gamma(lut)
        if np.any(codes < 0) or np.any(codes > 255):
            raise ValueError('Gamma-axis LUT codes outside 0..255')

    @classmethod
    def from_directory(cls, model_path, **kwargs):
        bank, metadata, background = load_raw_model(model_path)  # verifies asset hashes
        return cls(bank, metadata, background, **kwargs)

    def _project(self, weights):
        result = _Splat.apply(weights, self.responses, self.anchors,
                              self.config['radius'], self.roi, self.chunk_sources)
        return result.reshape(weights.shape[0], 1, self.roi[3], self.roi[2])

    def forward(self, codes, *, exposure_seconds=None, include_background=True, add_noise=False):
        """Return Bayer DN; codes are DN 0..255, not normalized RGB tensors.

        The API uses the full logical input layout even for a sensor ROI.
        Only patches overlapping that ROI contribute to its output/gradient.
        ``add_noise=False`` is accepted; requesting additional noise is rejected.
        """
        if add_noise:
            raise ValueError('Additional noise is not part of the retained deterministic model')
        expected = tuple(self.config['logical_shape_hw'])
        if codes.ndim != 4 or codes.shape[0] < 1 or codes.shape[1] != 1 or tuple(codes.shape[2:]) != expected:
            raise ValueError('Expected nonempty [B,1,Hlogical,Wlogical] input')
        if codes.dtype not in (torch.float32, torch.float64) or codes.dtype != self.responses.dtype or codes.device != self.responses.device:
            raise ValueError('Input and module must share float32/float64 dtype and device')
        if not torch.isfinite(codes).all() or torch.any(codes < self.lut_codes[0]) or torch.any(codes > self.lut_codes[-1]):
            raise ValueError('Codes outside calibrated LUT or nonfinite')
        reference = float(self.config['exposure_seconds'])
        target = reference if exposure_seconds is None else float(exposure_seconds)
        if not np.isfinite(target) or target <= 0:
            raise ValueError('Exposure must be finite and positive')
        scale = target/reference
        flat = codes.flatten(1)
        amplitude = self._amplitude(flat)
        signal = self._project(amplitude) * scale
        return signal + self.background if include_background else signal

    def _amplitude(self, flat):
        i = torch.searchsorted(self.lut_codes, flat.contiguous(), right=True).sub(1).clamp(0, self.lut_codes.numel()-2)
        coordinate = (flat/255.).pow(self.input_gamma)
        knots = (self.lut_codes/255.).pow(self.input_gamma)
        return self.lut_values[i] + (coordinate-knots[i]) * (self.lut_values[i+1]-self.lut_values[i]) / (knots[i+1]-knots[i])

    def binary_raw(self, soft):
        """Exact binary 0/G192 forward, soft-mask gradients at code 2/190."""
        if soft.ndim != 4 or soft.shape[0] < 1 or tuple(soft.shape[1:]) != (1, *self.config['logical_shape_hw']):
            raise ValueError("Expected a nonempty [B,1,540,960] soft mask")
        if soft.dtype != self.responses.dtype or soft.device != self.responses.device:
            raise ValueError("Soft mask and model must share dtype and device")
        if not torch.isfinite(soft).all() or torch.any((soft < 0) | (soft > 1)):
            raise ValueError("Expected finite probabilities in [0,1]")
        flat = soft.flatten(1)
        hard = (flat >= 0.5).to(flat.dtype)
        soft_codes = flat * 192
        near_codes = 2 + 188 * hard
        surrogate = self._amplitude(near_codes + (soft_codes - soft_codes.detach()))
        weights = self._amplitude(hard * 192) + (surrogate - surrogate.detach())
        return self._project(weights) + self.background
