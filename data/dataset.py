"""Native FHD sharp images and matching limited-range Y targets."""

import pathlib

import numpy as np
import torch

from data import image_io, imaging
from diff_capture import geometry

# Exhaustive uint8 neutral-RGB target map, using the original conversion.
# This preserves its FP64 color math -> FP32 -> /255 rounding exactly.
_GRAY_Y = (
    imaging.rgb_to_tensor(
        np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
    )[0, 0]
    .numpy()
    .copy()
)


class SharpDataset:
    """Read named images from a flat dataset without process-wide settings."""

    def __init__(self, root: pathlib.Path, image_size=geometry.IMAGE_SIZE):
        self.root = pathlib.Path(root)
        self.image_size = tuple(image_size)

    def path(self, filename: str) -> pathlib.Path:
        return self.root / filename

    def __getitem__(self, filename: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return uint8 gray [1,H,W] and FP32 Y [1,H,W]."""
        path = self.path(filename)
        rgb = image_io.read_rgb(path)
        if (
            path.suffix.lower() == ".png"
            and np.array_equal(rgb[..., 0], rgb[..., 1])
            and np.array_equal(rgb[..., 0], rgb[..., 2])
        ):
            neutral = rgb[..., 0]
            gray = torch.from_numpy(neutral.copy())[None]
            target = torch.from_numpy(_GRAY_Y[neutral])[None]
        else:
            # Retain decoder-specific grayscale conversion for color images.
            gray = torch.from_numpy(image_io.read_gray(path).copy())[None]
            target = imaging.rgb_to_tensor(rgb)[:1]
        if gray.shape[-2:] != self.image_size:
            raise ValueError(
                f"Expected native {self.image_size}, without resizing: {path}"
            )
        return gray, target

    def sample(
        self, filename: str, device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add the batch dimension and transfer one sample to the device."""
        gray, target = self[filename]
        return gray.float()[None].to(device) / 255, target[None].to(device)
