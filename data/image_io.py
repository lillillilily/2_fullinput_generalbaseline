"""Image and report serialization; no optical or learned operations."""

import json
import pathlib

import cv2
import numpy as np
import torch
from PIL import Image


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_gray(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    return gray


def read_u8(path, device):
    with Image.open(path) as im:
        if im.mode != "L":
            raise ValueError(f"Expected grayscale uint8 PNG: {path}")
        array = np.asarray(im).copy()
    return (
        torch.from_numpy(array).to(device=device, dtype=torch.float32)[
            None, None
        ]
        / 255
    )


def read_float32_dat(path, size_hw):
    """Read headerless little-endian float32, C row order, with no DN transform."""
    path = pathlib.Path(path)
    expected_bytes = int(np.prod(size_hw)) * 4
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} DAT bytes for {size_hw}")
    values = np.fromfile(path, dtype="<f4").reshape(size_hw)
    if not np.isfinite(values).all():
        raise ValueError("DAT contains nonfinite values")
    return values


def save_json(path, value):
    path = pathlib.Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_image(path, values):
    values = values.detach().float().cpu().numpy().squeeze()
    Image.fromarray(
        np.round(np.clip(values, 0, 1) * 255).astype(np.uint8)
    ).save(path)
