"""Separate physical image coordinates from the network's padded canvas."""

import dataclasses

import torch.nn.functional as F


@dataclasses.dataclass(frozen=True)
class ImageLayout:
    image_size: tuple[int, int] = (1080, 1920)
    multiple: int = 8
    placement: str = "symmetric"
    mode: str = "reflect"

    def __post_init__(self):
        if len(self.image_size) != 2 or any(
            type(n) is not int or n < 2 for n in self.image_size
        ):
            raise ValueError("image_size_hw must contain two integers >= 2")
        if self.image_size[0] * self.image_size[1] % 2:
            raise ValueError("Exact-half masks require an even pixel count")
        if (
            type(self.multiple) is not int
            or self.multiple < 8
            or self.multiple % 8
        ):
            raise ValueError(
                "padding.multiple must be a positive multiple of 8"
            )
        if self.placement != "symmetric" or self.mode != "reflect":
            raise ValueError(
                "Input padding uses symmetric placement and reflect mode"
            )
        left, right, top, bottom = self.padding
        if (
            max(top, bottom) >= self.image_size[0]
            or max(left, right) >= self.image_size[1]
        ):
            raise ValueError("Reflect padding must be smaller than the image")

    @property
    def canvas_size(self):
        return tuple(
            (n + self.multiple - 1) // self.multiple * self.multiple
            for n in self.image_size
        )

    @property
    def padding(self):
        h, w = (a - b for a, b in zip(self.canvas_size, self.image_size))
        return (w // 2, w - w // 2, h // 2, h - h // 2)

    @property
    def offset_yx(self):
        return (self.padding[2], self.padding[0])

    def pad(self, image):
        if tuple(image.shape[-2:]) != self.image_size:
            raise ValueError("Padding expects a full physical image")
        if not any(self.padding):
            return image
        # Flatten leading dimensions to support both BCHW and Bx2xCxHxW.
        flat = image.reshape(-1, 1, *self.image_size)
        return F.pad(flat, self.padding, mode=self.mode).reshape(
            *image.shape[:-2], *self.canvas_size
        )

    def unpad(self, image):
        if tuple(image.shape[-2:]) != self.canvas_size:
            raise ValueError("Unpadding expects a full network canvas")
        y, x = self.offset_yx
        h, w = self.image_size
        return image[..., y : y + h, x : x + w]

    def network_origins(self, physical_origins):
        return physical_origins + physical_origins.new_tensor(self.offset_yx)

    def crop_bounds(self, size, alignment=4):
        """Inclusive aligned canvas origins whose crops contain no padding."""
        bounds = []
        for n, offset in zip(self.image_size, self.offset_yx):
            first = (offset + alignment - 1) // alignment
            last = (offset + n - size) // alignment
            if first > last:
                raise ValueError(
                    "No aligned training crop fits the physical image"
                )
            bounds.append((first, last))
        return bounds
