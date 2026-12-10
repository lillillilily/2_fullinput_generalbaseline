"""Native-resolution Lab responses; coordinates come from measured metadata."""

import json
import pathlib

import numpy as np
import torch
from PIL import Image

from diff_capture import geometry as coordinates

DEFAULT_OPTIONS = {
    "response_files": {"1": "G255sparseDot80.tif"},
    "background_window": 49,
    "background_exclusion": 25,
    "background_percentile": None,
}


def lab_geometry(psf_dir):
    path = pathlib.Path(psf_dir) / "input_protocol.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Lab PSF is not ready: missing {path}. Add measured input_protocol.json "
            "and a matching linear response TIFF; example files are not loaded."
        )
    protocol = json.loads(path.read_text())
    image, coords, grid = (
        protocol[k] for k in ("image", "coordinates", "illumination")
    )
    image_size = (image.get("height"), image.get("width"))
    if (
        any(type(n) is not int or n < 25 for n in image_size)
        or image.get("channels") != 1
    ):
        raise ValueError(
            "Lab input protocol must describe a single-channel native image "
            "with integer height and width >= 25"
        )
    if any(
        coords.get(k) != v
        for k, v in {
            "index_base": 0,
            "origin": "top_left",
            "pair_order": "xy",
            "x_direction": "right",
            "y_direction": "down",
        }.items()
    ):
        raise ValueError(
            "Lab protocol requires zero-based top-left xy coordinates"
        )
    axes = [grid["y_positions"], grid["x_positions"]]
    first, pitch, sizes = [], [], []
    for positions, limit in zip(axes, image_size):
        if (
            len(positions) < 2
            or any(type(v) is not int for v in positions)
            or positions[0] < 12
            or positions[-1] >= limit - 12
        ):
            raise ValueError(
                "Lab ON coordinates must contain complete 25x25 windows"
            )
        steps = np.diff(positions)
        if steps[0] <= 0 or not np.all(steps == steps[0]):
            raise ValueError(
                "Lab ON coordinates must form a regular increasing grid"
            )
        first.append(positions[0])
        pitch.append(int(steps[0]))
        sizes.append(len(positions))
    checks = {
        "grid_rows": sizes[0],
        "grid_cols": sizes[1],
        "on_count": sizes[0] * sizes[1],
        "first_on_xy": first[::-1],
        "pitch_xy": pitch[::-1],
        "last_on_xy": [axes[1][-1], axes[0][-1]],
    }
    if any(grid.get(k) != v for k, v in checks.items()):
        raise ValueError(
            "Lab protocol grid metadata contradicts its coordinate arrays"
        )
    return coordinates.PSFGeometry(
        image_size=image_size,
        grid_size=tuple(sizes),
        first_node=tuple(first),
        pitch=tuple(pitch),
    )


def response_options(psf_dir, geometry):
    """Optional response metadata names TIFFs; preserve legacy defaults if absent."""
    path = pathlib.Path(psf_dir) / "response_protocol.json"
    if not path.is_file():
        return {}
    protocol = json.loads(path.read_text())
    shape = protocol.get("grid", {}).get("shape_hw")
    if shape is not None and tuple(shape) != geometry.image_size:
        raise ValueError(
            "Lab response_protocol grid size disagrees with input_protocol.json"
        )
    files = protocol.get("response_files")
    if files is None and "response_file" in protocol:
        files = {"1": protocol["response_file"]}
    if files is not None and (
        not isinstance(files, dict)
        or not files
        or any(
            not isinstance(k, str) or not isinstance(v, str) or not v
            for k, v in files.items()
        )
    ):
        raise ValueError(
            "Lab response_files must map string PSF IDs to TIFF filenames"
        )
    settings = {"response_files": files} if files is not None else {}
    kernel = protocol.get("blur_kernel", {})
    if "shape_hw" in kernel and kernel["shape_hw"] != [25, 25]:
        raise ValueError("Lab optical kernels must remain 25x25")
    for key in (
        "background_window",
        "background_exclusion",
        "background_percentile",
    ):
        if key in kernel:
            settings[key] = kernel[key]
    return settings


def load_lab_response(psf_dir, number, geometry, options=None):
    """Return corrected float kernels, Q8 feature sheet, and per-node diagnostics.

    Accept signed linear float32 responses, retaining their measurement precision.
    Clip negatives only when constructing kernels, then normalize downstream.
    Optional percentile correction estimates one scalar background per ON from
    a square annulus, subtracts it and clips negatives. No throughput gain.
    Feature encoding is separate: use at most one ON pitch per axis, centered
    inside a 64x64 storage cell, then peak-scale to Q8. FHD pitch=64 is unchanged.
    """
    settings = {
        **DEFAULT_OPTIONS,
        **response_options(psf_dir, geometry),
        **(options or {}),
    }
    outer, inner = (
        settings["background_window"],
        settings["background_exclusion"],
    )
    percentile = settings["background_percentile"]
    if percentile is not None and (
        type(outer) is not int
        or type(inner) is not int
        or inner < 25
        or inner % 2 != 1
        or outer % 2 != 1
        or outer <= inner
        or outer > min(geometry.pitch)
    ):
        raise ValueError(
            "Require odd 25 <= exclusion < background window <= ON pitch"
        )
    if percentile is not None and (
        isinstance(percentile, bool)
        or not np.isfinite(percentile)
        or not 0 <= percentile <= 100
    ):
        raise ValueError("background_percentile must be finite and in [0,100]")
    filename = settings["response_files"].get(str(number))
    if not filename:
        raise ValueError(f"No Lab response_files entry for PSF {number}")
    path = pathlib.Path(psf_dir) / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Lab PSF {number} is not ready: missing response TIFF {path}. "
            "Add the measured response or set response_file/response_files in response_protocol.json."
        )
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(
                "Expected a single native-resolution Lab response, not a kernel stack"
            )
        raw = np.asarray(image).copy()
    if (
        raw.ndim != 2
        or raw.shape != geometry.image_size
        or raw.dtype.kind not in "uif"
    ):
        raise ValueError(
            f"Expected native Lab response {geometry.image_size}; got {raw.shape}"
        )
    raw = raw.astype(np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("Lab response must be finite")
    rows, cols = geometry.grid_size
    kernels = np.empty((rows, cols, 25, 25), np.float32)
    cells = np.zeros((rows, cols, 64, 64), np.uint8)
    stats = []
    for r in range(rows):
        for c in range(cols):
            y = geometry.first_node[0] + r * geometry.pitch[0]
            x = geometry.first_node[1] + c * geometry.pitch[1]
            bg = 0.0
            if percentile is not None:
                radius = outer // 2
                y0, y1 = max(0, y - radius), min(raw.shape[0], y + radius + 1)
                x0, x1 = max(0, x - radius), min(raw.shape[1], x + radius + 1)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                ring = raw[y0:y1, x0:x1][
                    (abs(yy - y) > inner // 2) | (abs(xx - x) > inner // 2)
                ]
                if not ring.size:
                    raise ValueError(
                        f"No background samples at Lab node {(r, c)}"
                    )
                bg = float(np.percentile(ring, percentile, method="linear"))
            patch = raw[y - 12 : y + 13, x - 12 : x + 13]
            kernel = np.maximum(patch - bg, 0)
            if kernel.sum() <= 0:
                raise ValueError(
                    f"Zero-energy Lab kernel after background removal at {(r, c)}"
                )
            kernels[r, c] = kernel
            # A Q-FHD pitch of 32 must not include its neighboring ON centers.
            height, width = (min(64, step) for step in geometry.pitch)
            y0, y1 = (
                max(0, y - height // 2),
                min(raw.shape[0], y + (height + 1) // 2),
            )
            x0, x1 = (
                max(0, x - width // 2),
                min(raw.shape[1], x + (width + 1) // 2),
            )
            cell = np.zeros((64, 64), np.float32)
            cell[y0 - y + 32 : y1 - y + 32, x0 - x + 32 : x1 - x + 32] = (
                np.maximum(raw[y0:y1, x0:x1] - bg, 0)
            )
            peak = cell.max()
            if peak <= 0:
                raise ValueError(f"Zero-energy Lab feature window at {(r, c)}")
            cells[r, c] = np.rint(cell / peak * 255).astype(np.uint8)
            stats.append(
                {
                    "row": r,
                    "col": c,
                    "on_xy": [x, y],
                    "background": bg,
                    "raw_kernel_sum": float(patch.sum()),
                    "corrected_kernel_sum": float(kernel.sum()),
                }
            )
    sheet = cells.transpose(0, 2, 1, 3).reshape(geometry.sheet_size)
    return (
        torch.from_numpy(kernels),
        torch.from_numpy(sheet.astype(np.float32)),
        stats,
    )
