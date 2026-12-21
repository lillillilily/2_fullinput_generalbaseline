"""Optional preserved Lab diagnostic: run as python -m tools.diagnose_psf."""

import argparse
import dataclasses
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from diff_capture.psf_io import load_bank
from experiment.config import load_config
from tools import psf_analysis, psf_export


@dataclasses.dataclass(frozen=True)
class DiagnosticPaths:
    old_root: Path
    nodes: Path
    prior: Path
    expected_new: Path
    scale_script: Path
    output: Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-config", type=Path, required=True)
    parser.add_argument("--new-config", type=Path, required=True)
    return parser.parse_args()


def load_inputs(args, paths):
    """Load external measured artifacts explicitly; no import-time IO."""
    old = load_bank(load_config(args.old_config), [1])
    new = load_bank(load_config(args.new_config), [1])
    spec = importlib.util.spec_from_file_location("zemax_scale", paths.scale_script)
    scale = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scale)
    raw = np.array(Image.open(paths.old_root / "G255sparseDot80.tif"))
    protocol = json.loads((paths.old_root / "input_protocol.json").read_text())[
        "illumination"
    ]
    with np.load(paths.nodes / "kernels.npz") as archive:
        data = {name: archive[name].copy() for name in archive.files}
    sharp = np.array(Image.open(paths.prior / "input_float32.tif"))
    real = np.fromfile(paths.prior / "G192_Normalized.DAT", dtype="<f4").reshape(
        540, 960
    ) * np.float32(128)
    return old, new, scale.half_scale, raw, protocol, data, sharp, real


def run_analysis(args, paths):
    old, new, half_scale, raw, protocol, data, sharp, real = load_inputs(args, paths)
    variants = psf_analysis.old_variants(old, raw, protocol, half_scale)
    additional, invariant, mass = psf_analysis.new_variants(new, data)
    variants.update(additional)
    rows, images, local = psf_analysis.simulate_variants(variants, sharp, real)
    expected = np.array(Image.open(paths.prior / "blur_float32.tif"))
    assert np.max(abs(images["1109_current"] - expected)) < 1e-3
    assert np.array_equal(
        images["new_current"], np.array(Image.open(paths.expected_new))
    )
    psf_export.save_images(paths.output, rows, images)
    psf_export.save_report(paths.output, paths, rows, invariant, mass)
    return rows, images, local, real


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = DiagnosticPaths(
        root.parent / "dataset_FHD/PSF_LAB",
        root.parent / "dataset_960-540/PSF_LAB_1124_01",
        root / "runs/lab_qfhd_dat_blur_20261123",
        root / "runs/lab_qfhd_1124_shiftdot_real_comparison/new_psf_float32.tif",
        root.parent / "dataset_960-540/PSF_Zemax/generate.py",
        root / "runs/psf_ablation_1124",
    )
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/psf_ablation_mpl")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/psf_ablation_cache")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.set_num_threads(4)
    paths.output.mkdir(exist_ok=False)
    rows, images, local, real = run_analysis(args, paths)
    psf_export.plot_images(plt, paths.output, rows, images, real)
    psf_export.plot_kernels(plt, paths.output, local)


if __name__ == "__main__":
    main()
