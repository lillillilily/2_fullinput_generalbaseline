"""Optional Lab diagnostic serialization and plotting; no model dependencies."""

import hashlib
import json

import numpy as np
from PIL import Image


def save_report(output, paths, rows, invariant, processing_mass):
    report = dict(
        metrics=rows,
        normalization_gain128_max_abs_error=invariant,
        new_removed_mass=processing_mass,
        operations={
            "1109_current": "FHD 25x25 coefficients with only node coordinates halved; existing baseline",
            "1109_half_point_13": "FHD 25x25 sampled at even offsets, yielding 13x13; renormalized, zero-padded",
            "1109_half_area_13": "FHD 25x25 integrated into centered width-two bins; 13x13, zero-padded",
            "1109_point_full_25": "49x49 signed FHD source sampled at even offsets to 25x25 QFHD; clip negatives, normalize",
            "1109_point_full_25_bg": "previous variant minus median of ring outside central 13x13, clip, normalize",
            "1109_half_point_short_support": "point13 restricted to offsets -1..2 on each axis, an extraction support diagnostic",
            "new_no_bg_no_threshold": "same exclusive ownership, all nonnegative raw samples retained",
            "new_bg_no_threshold": "same ownership/background correction; threshold and connectivity removal disabled",
            "new_current": "saved new bank, including background correction and connected threshold support",
        },
        limitations=[
            "Same saved ShiftDot and real pair; no registration or gain fitting.",
            "Pitch-4 resampling of an existing pitch-2 response does not undo prior RAW/GEO processing.",
            "Disabling new thresholds does not undo the exclusive ownership boundary.",
            "Lower RMSE on this pair is not proof of a physically accurate PSF.",
        ],
        source_hashes={
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                paths.prior / "input_float32.tif",
                paths.prior / "G192_Normalized.DAT",
                paths.old_root / "G255sparseDot80.tif",
                paths.nodes / "kernels.npz",
            ]
        },
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def save_images(output, rows, images):
    for name, result in images.items():
        Image.fromarray(result).save(output / f"{name}.tif", compression="tiff_deflate")
        print(name, rows[name]["interior12"]["rmse"], flush=True)


def plot_images(plt, output, rows, images, real):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    names = list(rows)
    axes[0].barh(names, [rows[name]["interior12"]["rmse"] for name in names])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("RMSE vs real (12px border excluded)")
    for name in (
        "1109_current",
        "1109_half_point_13",
        "new_no_bg_no_threshold",
        "new_current",
    ):
        axes[1].plot(np.arange(140, 212), images[name][358, 140:212], label=name)
    axes[1].plot(
        np.arange(140, 212), real[358, 140:212], color="black", lw=2, label="real"
    )
    axes[1].set_title("Same ShiftDot input; row y=358")
    axes[1].legend(fontsize=8)
    fig.savefig(output / "ablation.png", dpi=170)
    plt.close(fig)


def plot_kernels(plt, output, local):
    yy, xx = np.mgrid[-12:13, -12:13]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for name in (
        "1109_current",
        "1109_half_point_13",
        "new_no_bg_no_threshold",
        "new_current",
    ):
        kernel = local[name][0]
        axes[0].plot(np.arange(-12, 13), kernel.sum(0), label=name)
        axes[1].plot(
            np.arange(13),
            [float(kernel[(abs(xx) <= r) & (abs(yy) <= r)].sum()) for r in range(13)],
            label=name,
        )
    axes[0].set_title("Kernel x marginal at (170,358)")
    axes[0].set_yscale("log")
    axes[1].set_title("Cumulative energy within square radius")
    axes[1].legend(fontsize=8)
    fig.savefig(output / "kernel_profiles.png", dpi=170)
    plt.close(fig)
