"""Load fixed optical kernels and separately encoded model conditions."""

import dataclasses
import hashlib
import json
import pathlib

import numpy as np
import torch
from PIL import Image

from diff_capture import geometry as coordinates
from diff_capture import lab

KERNEL_SIZE = 25
RADIUS = KERNEL_SIZE // 2


@dataclasses.dataclass(frozen=True)
class PSFBank:
    """FP32 sum-one kernels, Q8 model sheets, and absolute node geometry."""

    geometry: coordinates.PSFGeometry
    numbers: tuple[int, ...]
    kernels: torch.Tensor
    conditions: torch.Tensor
    diagnostics: list


def normalize_kernels(kernels: torch.Tensor) -> torch.Tensor:
    """Normalize each nonnegative kernel to sum one without Q8 conversion."""
    total = kernels.sum(dim=(-2, -1), keepdim=True)
    if (
        not torch.isfinite(kernels).all()
        or (kernels < 0).any()
        or (total <= 0).any()
    ):
        raise ValueError("Invalid optical PSF kernels")
    return (kernels / total).contiguous()


def load_psfs(
    root: pathlib.Path,
    numbers,
    geometry=None,
    lab_options=None,
    storage_format="png",
) -> PSFBank:
    """Read Lab TIFF or Zemax sheets; preserve native kernel intensity precision."""
    root = pathlib.Path(root)
    if geometry is None or geometry.method == "lab_shot":
        measured = lab.lab_geometry(root)
        if geometry is not None and geometry != measured:
            raise ValueError("Lab geometry disagrees with input_protocol.json")
        geometry = measured
    grids, maps, diagnostics = [], [], []
    for number in numbers:
        if geometry.method == "lab_shot":
            kernels, sheet, stats = lab.load_lab_response(
                root, number, geometry, lab_options
            )
            diagnostics.append(stats)
        else:
            suffix = "tif" if storage_format == "float32_tiff" else "png"
            with Image.open(root / f"psf{number}.{suffix}") as image:
                values = np.asarray(image).copy()
                if storage_format == "float32_tiff" and (
                    image.mode != "F" or values.dtype != np.float32
                ):
                    raise ValueError(
                        "Numeric Zemax TIFF must be single-channel float32"
                    )
                sheet = torch.from_numpy(
                    np.asarray(image.convert("F"), dtype=np.float32).copy()
                )
            if not torch.isfinite(sheet).all() or (sheet < 0).any():
                raise ValueError(
                    "Zemax sheet must contain finite nonnegative values"
                )
            if tuple(sheet.shape) != geometry.sheet_size:
                raise ValueError(
                    f"Unexpected Zemax PSF sheet shape: {sheet.shape}"
                )
            rows, cols = geometry.grid_size
            cell_h, cell_w = sheet.shape[0] // rows, sheet.shape[1] // cols
            cells = sheet.reshape(rows, cell_h, cols, cell_w).permute(
                0, 2, 1, 3
            )
            top, left = cell_h // 2 - RADIUS, cell_w // 2 - RADIUS
            kernels = cells[
                ..., top : top + KERNEL_SIZE, left : left + KERNEL_SIZE
            ]
            if storage_format == "float32_tiff":
                # Optical values remain FP32. Only learned conditions use Q8.
                peaks = cells.amax(dim=(-1, -2), keepdim=True)
                if (peaks <= 0).any():
                    raise ValueError("Empty Zemax condition cell")
                encoded = torch.round(cells / peaks * 255)
                sheet = encoded.permute(0, 2, 1, 3).reshape(geometry.sheet_size)
        grids.append(normalize_kernels(kernels))
        maps.append(sheet.div(255.0))
    return PSFBank(
        geometry,
        tuple(numbers),
        torch.stack(grids),
        torch.stack(maps).unsqueeze(1),
        diagnostics,
    )


def scale_node_coordinates(bank, image_size) -> PSFBank:
    """Map node coordinates to another image size, keeping kernels/features exact.

    Uses target/source dimension ratios, not endpoint alignment. For FHD to
    Q-FHD, centers and pitches are divided by two. Kernel pixel offsets are
    unchanged: this is a coordinate-only model, not physical PSF resampling.
    Diagnostics retain the original measurement coordinates and DN values.
    """
    source = bank.geometry
    if source.method != "lab_shot":
        raise ValueError("scale_nodes currently supports Lab PSFs only")
    image_size = tuple(image_size)
    if len(image_size) != 2 or any(
        type(v) is not int or v < 25 for v in image_size
    ):
        raise ValueError("Target image dimensions must be integers >= 25")

    def scaled(values):
        output = []
        for value, target, original in zip(
            values, image_size, source.image_size
        ):
            numerator = value * target
            if numerator % original:
                raise ValueError("Scaled Lab node coordinates must be integers")
            output.append(numerator // original)
        return tuple(output)

    first, pitch = scaled(source.first_node), scaled(source.pitch)
    if min(pitch) < 1:
        raise ValueError("Scaled Lab node pitch must be positive")
    geometry = dataclasses.replace(
        source,
        image_size=image_size,
        first_node=first,
        pitch=pitch,
        offset_yx=scaled(source.offset_yx),
    )
    return dataclasses.replace(bank, geometry=geometry)


def load_bank(config, numbers) -> PSFBank:
    """Choose the source-specific loader using the user configuration."""
    if config.psf_format == "lab_kernel_npz":
        if config.psf_coordinate_mapping != "native":
            raise ValueError("Extracted node kernels require native coordinates")
        return load_node_bank(config.psf_root, numbers, config.image_size_hw)
    coords = (
        lab.lab_geometry(config.psf_root)
        if config.source == "lab"
        else coordinates.geometry_for_method("zemax", config.image_size_hw)
    )
    if config.psf_coordinate_mapping == "scale_nodes":
        # Extract at measured FHD coordinates BEFORE changing application nodes.
        bank = load_psfs(
            config.psf_root, numbers, coords, storage_format=config.psf_format
        )
        return scale_node_coordinates(bank, config.image_size_hw)
    if coords.image_size != tuple(config.image_size_hw):
        raise ValueError(
            "Image size differs from the measured Lab PSF protocol"
        )
    if config.source == "zemax":
        if config.psf_format == "float32_tiff":
            protocol = json.loads(
                (config.psf_root / "protocol.json").read_text()
            )
            expected = {
                "target_image_size_hw": list(config.image_size_hw),
                "grid_size_rc": list(coords.grid_size),
                "stored_kernel_hw": [KERNEL_SIZE, KERNEL_SIZE],
                "storage_cell_hw": [coords.cell_size, coords.cell_size],
            }
            if any(
                protocol.get(key) != value for key, value in expected.items()
            ):
                raise ValueError(
                    "Zemax TIFF protocol differs from configured geometry"
                )
        elif tuple(config.image_size_hw) != (1080, 1920):
            raise ValueError(
                "Legacy Zemax PNGs are FHD; select matching TIFF PSFs for another resolution"
            )
    return load_psfs(
        config.psf_root, numbers, coords, storage_format=config.psf_format
    )


def load_node_bank(root, numbers, image_size):
    """Read individual 25x25 kernels; keep conditions compact, without a sheet."""
    root = pathlib.Path(root)
    protocol = json.loads((root / "protocol.json").read_text())
    numbers = tuple(numbers)
    if protocol.get("format") != "lab_kernel_npz" or numbers != (protocol.get("psf_number"),):
        raise ValueError("Node bank format or requested PSF numbers disagree")
    if protocol.get("image_size_hw") != list(image_size):
        raise ValueError("Node bank image size differs from configuration")
    path = root / protocol["kernel_file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != protocol["kernel_sha256"]:
        raise ValueError("Node kernel hash differs from protocol")
    with np.load(path, allow_pickle=False) as data:
        xs, ys = data["x_positions"], data["y_positions"]
        centers, kernels, valid = data["centers_xy"], data["kernels"], data["valid"]
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        expected = np.stack((xx, yy), -1).reshape(-1, 2)
        if not np.array_equal(centers, expected) or not valid.all():
            raise ValueError("Node centers must be a complete valid rectangular grid")
        for axis, limit in ((xs, image_size[1]), (ys, image_size[0])):
            if (len(axis) < 2 or axis.dtype.kind not in "iu" or axis[0] < 0
                or axis[-1] >= limit or np.diff(axis)[0] <= 0
                or not np.all(np.diff(axis) == np.diff(axis)[0])):
                raise ValueError("Expected regular native integer node coordinates")
        if kernels.dtype != np.float32 or kernels.shape != (len(centers),25,25):
            raise ValueError("Expected FP32 [N,25,25] kernels")
        if not np.allclose(kernels.sum((-1,-2)), 1, rtol=0, atol=2e-6):
            raise ValueError("Stored kernels must sum to one")
        tensor = normalize_kernels(torch.from_numpy(kernels.copy())).reshape(1,len(ys),len(xs),25,25)
    geometry = coordinates.PSFGeometry(image_size=tuple(image_size),
        grid_size=(len(ys),len(xs)), first_node=(int(ys[0]),int(xs[0])),
        pitch=(int(ys[1]-ys[0]),int(xs[1]-xs[0])))
    # Same peak-Q8 feature convention as Lab; only active 25x25 coefficients
    # are stored, in [PSF,625,rows,cols] order. No giant 64x64 tiled sheet.
    conditions = torch.round(tensor / tensor.amax((-1,-2),keepdim=True) * 255) / 255
    conditions = conditions.flatten(-2).permute(0,3,1,2).contiguous()
    return PSFBank(geometry,numbers,tensor,conditions,[protocol])


def kernels_at(bank, centers_xy, number=1):
    """Return [N,25,25] bilinear kernels at native (possibly fractional) xy."""
    xy = torch.as_tensor(centers_xy, dtype=torch.float32, device=bank.kernels.device)
    if xy.ndim != 2 or xy.shape[1] != 2 or not torch.isfinite(xy).all():
        raise ValueError("Expected finite [N,2] xy coordinates")
    g=bank.geometry
    if g.method != "lab_shot":
        raise ValueError("kernels_at currently expects a measured Lab grid")
    x=((xy[:,0]-g.first_node[1])/g.pitch[1]).clamp(0,g.grid_size[1]-1)
    y=((xy[:,1]-g.first_node[0])/g.pitch[0]).clamp(0,g.grid_size[0]-1)
    ix=x.floor().long().clamp(max=g.grid_size[1]-2)
    iy=y.floor().long().clamp(max=g.grid_size[0]-2)
    fx,fy=x-ix,y-iy
    k=bank.kernels[bank.numbers.index(number)]
    return sum(k[iy+dy,ix+dx]*weight[:,None,None] for dy,dx,weight in
               ((0,0,(1-fy)*(1-fx)),(0,1,(1-fy)*fx),(1,0,fy*(1-fx)),(1,1,fy*fx)))
