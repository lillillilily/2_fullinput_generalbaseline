"""Explicit sensor-G DN backend. No ISP, YCbCr conversion or Q8 quantization."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn

PACKAGE = Path(__file__).resolve().parent
RUNTIME = PACKAGE / "assets"
SHAPE = (540, 960)
DN_SCALE = 15375.0  # sensor white (16383) minus metadata black (1008)


def verify_runtime():
    """Verify retained runtime files; return stable source identity for resume."""
    manifest = json.loads((RUNTIME / "manifest.json").read_text())
    if manifest.get("schema") != "green_plugin_runtime_v1":
        raise ValueError("Unsupported Green plugin manifest")
    for name, digest in manifest["files_sha256"].items():
        path = PACKAGE / name
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(f"Changed Green runtime file: {path}")
    return manifest["source_manifest_sha256"]


def measured_condition(grid=(12, 16)):
    """Native signed 13x13 Bayer response descriptors at logical grid nodes.

    This is a network condition, not a normalized convolution PSF. Retains
    Bayer phase and amplitude; the actual optical forward uses every source.
    """
    bank = np.load(RUNTIME / "model/responses.npy", mmap_mode="r")
    yy = np.rint(np.linspace(0, SHAPE[0] - 1, grid[0])).astype(int)
    xx = np.rint(np.linspace(0, SHAPE[1] - 1, grid[1])).astype(int)
    cells = np.array(bank[yy[:, None], xx[None, :]], copy=True)
    sheet = cells.transpose(0, 2, 1, 3).reshape(grid[0]*13, grid[1]*13)
    return torch.from_numpy(sheet)[None, None] / DN_SCALE


class GreenSimulator(nn.Module):
    """Full panel codes + actual binary mask -> G DN and fixed valid support.

    Crop is (y,x,height,width) in output coordinates. The entire physical
    input is always rendered before slicing, preserving all contributions.
    The current handoff has clipping before averaging: a single fused linear
    sparse map would not be equivalent and is deliberately not used.
    """
    def __init__(self, *, golden_pos=None):
        super().__init__()
        from .core.green_torch import GreenCapture
        self.operator = GreenCapture(golden_pos=golden_pos)

    def forward(self, codes, mask=None, *, crop=None, tiff_round=False):
        if mask is not None:
            if mask.shape != codes.shape or not torch.isfinite(mask).all():
                raise ValueError("Mask must be finite and match full panel codes")
            if torch.any((mask.detach() != 0) & (mask.detach() != 1)):
                raise ValueError("Physical mask must be binary (STE tensors accepted)")
            codes = codes * mask  # before LUT, never after capture
        with torch.autocast(device_type=codes.device.type, enabled=False):
            image = self.operator(codes.float(), tiff_round=tiff_round)
        if crop is not None:
            y, x, h, w = crop
            if any(type(v) is not int for v in crop) or min(y,x)<0 or min(h,w)<1 or y+h>SHAPE[0] or x+w>SHAPE[1]:
                raise ValueError("Crop outside physical Green output")
            image = image[..., y:y+h, x:x+w]
        return image, torch.ones_like(image, dtype=torch.bool)

    def binary_g192(self, soft_mask):
        """Handoff's 0/G192 forward with code-2/190 surrogate gradients.

        This is explicitly distinct from the exact continuous-code derivative.
        Both on and off mask sites receive the handoff's approximate gradient.
        """
        with torch.autocast(device_type=soft_mask.device.type, enabled=False):
            image = self.operator.forward_binary(soft_mask.float())
        return image, torch.ones_like(image, dtype=torch.bool)

    def full_and_pair(self, codes, mask, *, crop=None):
        return (self(codes, crop=crop), self(codes, mask, crop=crop),
                self(codes, 1-mask, crop=crop))
