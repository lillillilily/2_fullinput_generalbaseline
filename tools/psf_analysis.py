"""Pure array metrics for the optional measured-PSF comparison tool."""

import dataclasses

import numpy as np
import torch
import torch.nn.functional as F

from diff_capture.psf import kernels_at
from diff_capture.spatial_blur import SpatialBlur


def metrics(simulated: np.ndarray, measured: np.ndarray) -> dict[str, float]:
    """Compare aligned [H,W] linear-DN arrays without clipping or file IO."""
    simulated = simulated.astype(np.float64)
    measured = measured.astype(np.float64)
    difference = simulated - measured
    return dict(
        rmse=float(np.sqrt(np.mean(difference * difference))),
        mae=float(np.abs(difference).mean()),
        mean_sim_minus_real=float(difference.mean()),
        pearson_r=float(np.corrcoef(simulated.ravel(), measured.ravel())[0, 1]),
    )


def normalize(values):
    values = np.maximum(np.asarray(values, dtype=np.float32), 0)
    return values / values.sum((-1, -2), keepdims=True)


def replace(bank, values):
    values = normalize(values)
    if values.ndim == 3:
        values = values.reshape(*bank.geometry.grid_size, 25, 25)
    # Compact feature shape only marks the dense optical path in this audit.
    return dataclasses.replace(
        bank,
        kernels=torch.from_numpy(values.copy())[None],
        conditions=torch.zeros((1, 625, *bank.geometry.grid_size)),
    )


def old_variants(old, raw, protocol, half_scale):
    """Pure legacy-support variants from an already loaded native response."""
    old25 = old.kernels[0].numpy()
    # Two explicit conventions: direct pitch-4 sampling vs centered area bins.
    point = np.pad(old25[..., ::2, ::2], ((0, 0), (0, 0), (6, 6), (6, 6)))
    area = np.pad(half_scale(old25), ((0, 0), (0, 0), (6, 6), (6, 6)))
    # 49 FHD pixels span 25 QFHD samples. No cross-node contamination at pitch 64.
    raw49 = np.stack(
        [
            raw[y - 24 : y + 25, x - 24 : x + 25]
            for y in protocol["y_positions"]
            for x in protocol["x_positions"]
        ]
    ).reshape(17, 30, 49, 49)
    point25 = raw49[..., ::2, ::2]
    yy, xx = np.mgrid[-12:13, -12:13]
    ring = (abs(yy) > 6) | (abs(xx) > 6)
    bg_old = np.median(point25[..., ring], axis=-1)
    # Approximate the limited one-dot footprint, to isolate support effects.
    short = np.zeros((25, 25), np.float32)
    short[11:15, 11:15] = 1
    variants = {
        "1109_current": old,
        "1109_half_point_13": replace(old, point),
        "1109_half_area_13": replace(old, area),
        "1109_point_full_25": replace(old, point25),
        "1109_point_full_25_bg": replace(old, point25 - bg_old[..., None, None]),
        "1109_half_point_short_support": replace(old, point * short),
    }
    return variants


def new_variants(new, data):
    """Pure ownership/background variants from loaded extraction arrays."""
    variants = {}
    rawnew = data["raw_patches_25x25"]
    owned = data["ownership_25x25"]
    bg = data["background_dn"][:, None, None]
    rawowned = np.where(owned, rawnew, 0)
    corrected = np.where(owned, np.maximum(rawnew - bg, 0), 0)
    variants["new_no_bg_no_threshold"] = replace(new, rawowned)
    variants["new_bg_no_threshold"] = replace(new, corrected)
    variants["new_current"] = new
    # Brightness scaling before sum normalization must not change shape.
    invariant = float(
        np.max(abs(normalize(rawowned) - normalize(rawowned * np.float32(128))))
    )
    processing_mass = dict(
        background_removed_median_fraction=float(
            np.median(1 - corrected.sum((1, 2)) / rawowned.sum((1, 2)))
        ),
        threshold_removed_median_fraction=float(
            np.median(data["removed_positive_energy_fraction"])
        ),
    )
    return variants, invariant, processing_mass


def kernel_statistics(kernels):
    """Return moments and central energies for [N,25,25] kernels."""
    yy, xx = np.mgrid[-12:13, -12:13]
    result = []
    for kernel in kernels:
        cx = float((kernel * xx).sum())
        cy = float((kernel * yy).sum())
        result.append(
            dict(
                cx=cx,
                cy=cy,
                sigma_x=float(np.sqrt((kernel * (xx - cx) ** 2).sum())),
                sigma_y=float(np.sqrt((kernel * (yy - cy) ** 2).sum())),
                energy_3x3=float(kernel[11:14, 11:14].sum()),
                energy_5x5=float(kernel[10:15, 10:15].sum()),
            )
        )
    return result


@torch.inference_mode()
def simulate_variants(variants, sharp, real):
    """Pure synthetic images and metrics; no plots or file operations."""
    context = F.pad(torch.from_numpy(sharp)[None, None], (12,) * 4, mode="reflect")
    rows = {}
    images = {}
    local = {}
    for name, bank in variants.items():
        result = SpatialBlur(bank)(context, torch.tensor([[0, 0]]), torch.tensor([0]))[
            0, 0
        ].numpy()
        images[name] = result
        rows[name] = {
            "full": metrics(result, real),
            "interior12": metrics(result[12:-12, 12:-12], real[12:-12, 12:-12]),
            "roi": metrics(result[320:392, 140:212], real[320:392, 140:212]),
        }
        kernels = kernels_at(bank, [[170, 358], [480, 268]]).numpy()
        local[name] = kernels
        rows[name]["kernels_at_roi_and_center"] = kernel_statistics(kernels)
    return rows, images, local
