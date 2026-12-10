"""Selectable PSF geometry shared by optical blur and model features.

The source 4K pattern has ON=(65+128*c, 56+128*r). With phase=(1,0),
FHD ON=(32+64*c, 28+64*r). Image cells clip at the frame boundary;
PSF storage cells always remain 64x64 with their origin at (32,32).
Zemax uses 12x16 full-frame endpoint nodes instead of measured ON coordinates.
"""

import dataclasses

import torch


@dataclasses.dataclass(frozen=True)
class PSFGeometry:
    image_size: tuple[int, int] = (1080, 1920)
    grid_size: tuple[int, int] = (17, 30)
    first_node: tuple[int, int] = (28, 32)
    pitch: tuple[int, int] = (64, 64)
    cell_size: int = 64
    kernel_size: int = 25
    method: str = "lab_shot"
    field_size: tuple[int, int] | None = None
    offset_yx: tuple[int, int] = (0, 0)

    def __post_init__(self):
        if self.kernel_size != 25:
            raise ValueError("This baseline uses fixed 25x25 optical kernels")
        if self.method not in ("zemax", "lab_shot"):
            raise ValueError("psf_method must be zemax or lab_shot")

    @property
    def sheet_size(self):
        return tuple(n * self.cell_size for n in self.grid_size)

    def image_cell(self, row, col):
        """Return clipped (y0,y1,x0,x1); this does not resize PSF kernels."""
        if self.method != "lab_shot":
            raise ValueError(
                "Measured image-cell partition applies only to lab_shot"
            )
        if not (0 <= row < self.grid_size[0] and 0 <= col < self.grid_size[1]):
            raise ValueError("Cell index outside PSF grid")
        y = self.first_node[0] + self.pitch[0] * row
        x = self.first_node[1] + self.pitch[1] * col
        hy, hx = self.pitch[0] // 2, self.pitch[1] // 2
        return (
            max(0, y - hy),
            min(self.image_size[0], y + self.pitch[0] - hy),
            max(0, x - hx),
            min(self.image_size[1], x + self.pitch[1] - hx),
        )


FHD = PSFGeometry()
IMAGE_SIZE = FHD.image_size
PSF_SHEET_SIZE = FHD.sheet_size


def geometry_for_method(method, image_size=(1080, 1920)):
    """Explicit immutable geometry; no process-wide mode switch or cache mutation."""
    if method == "lab_shot":
        if tuple(image_size) != FHD.image_size:
            raise ValueError(
                "Lab geometry must come from its measured protocol"
            )
        return FHD
    if method == "zemax":
        return PSFGeometry(
            image_size=tuple(image_size), grid_size=(12, 16), method="zemax"
        )
    raise ValueError("psf_method must be zemax or lab_shot")


def validate_window(size, origins, batch, full_size=IMAGE_SIZE, alignment=1):
    if len(size) != 2 or any(n <= 0 or n % alignment for n in size):
        raise ValueError(
            f"Window dimensions must be positive multiples of {alignment}"
        )
    if any(n > limit for n, limit in zip(size, full_size)):
        raise ValueError("Window exceeds image bounds")
    if origins is None:
        if tuple(size) != tuple(full_size):
            raise ValueError("Cropped windows require absolute origins")
        return
    if origins.shape != (batch, 2) or origins.dtype != torch.long:
        raise ValueError("origins must be int64 [B,2] in (y,x) order")
    if origins.device.type != "meta":
        if bool(
            (
                (origins < 0)
                | (
                    origins + origins.new_tensor(size)
                    > origins.new_tensor(full_size)
                )
            ).any()
        ):
            raise ValueError("Window outside image bounds")


def node_axis(length, origin, axis, geometry=FHD, device=None):
    """Fractional node indices; outside measured support uses the edge node."""
    if geometry.method == "zemax":
        return (
            (
                torch.arange(length, device=device).float()
                + origin
                - geometry.offset_yx[axis]
            )
            * (geometry.grid_size[axis] - 1)
            / ((geometry.field_size or geometry.image_size)[axis] - 1)
        ).clamp(0, geometry.grid_size[axis] - 1)
    return (
        (
            torch.arange(length, device=device).float()
            + origin
            - geometry.offset_yx[axis]
            - geometry.first_node[axis]
        )
        / geometry.pitch[axis]
    ).clamp(0, geometry.grid_size[axis] - 1)
