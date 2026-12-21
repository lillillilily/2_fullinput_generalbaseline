"""Unmasked display-code inputs, kept distinct from captured sensor-G DN."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch


def read_panel_codes(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        a = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".png":
        with Image.open(path) as image:
            a = np.array(image)
    else:
        raise ValueError("Panel input must be PNG or NPY")
    native = a.shape[:2] == (2160, 3840)
    if not native and a.shape[:2] != (540, 960):
        raise ValueError("Panel must be native 2160x3840 or logical 540x960")
    if a.ndim == 3 and a.shape[2] == 3:
        if native:
            if np.any(a[..., 0]) or np.any(a[..., 2]):
                raise ValueError("Native RGB panel must emit green only")
        elif not (np.array_equal(a[...,0], a[...,1]) and np.array_equal(a[...,1], a[...,2])):
            raise ValueError("Logical RGB panel channels must be identical")
        a = a[...,1]
    if a.ndim != 2 or a.dtype.kind not in "uif" or not np.isfinite(a).all() or np.any((a<0)|(a>255)):
        raise ValueError("Panel codes must be finite numeric values in 0..255")
    if native:
        logical = a[::4,1::4]
        if np.count_nonzero(a) != np.count_nonzero(logical):
            raise ValueError("Native input must use the calibrated (4x+1,4y) lattice")
        a = logical
    return torch.from_numpy(np.array(a, dtype=np.float32, copy=True))[None,None]
