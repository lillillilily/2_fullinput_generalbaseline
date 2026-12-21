"""Evaluation artifacts and progress reporting; no restoration mathematics."""

import csv
import dataclasses
from pathlib import Path

import numpy as np
import torch

from data import image_io


@dataclasses.dataclass(frozen=True)
class EvaluationPolicy:
    """Existing export cadence, kept separate from metric computation."""

    validation_samples: int = 2
    progress_interval: int = 25


@dataclasses.dataclass
class EvaluationSample:
    """Batch-one outputs; restored [1,3,H,W], target/optional masks [1,1,H,W]."""

    restored: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor | None = None
    soft: torch.Tensor | None = None
    preview: torch.Tensor | None = None


def score_writer(stream):
    """Create the unchanged per-image CSV schema."""
    writer = csv.DictWriter(
        stream,
        fieldnames=[
            "filename",
            "psf_number",
            "mse_y",
            "psnr_y",
            "ssim_y",
            "open_fraction",
            "seconds",
        ],
    )
    writer.writeheader()
    return writer


def save_sample(output_dir: Path, sample: EvaluationSample) -> None:
    """Save display PNGs and unclipped Y arrays without changing numeric values."""
    output_dir.mkdir()
    tensors = dict(
        mask=sample.mask,
        soft=sample.soft,
        restored=sample.restored[:, 0],
        gt=sample.target,
        preview=sample.preview,
    )
    for label, tensor in tensors.items():
        if tensor is not None:
            image_io.save_image(output_dir / f"{label}.png", tensor)
    np.savez_compressed(
        output_dir / "values.npz",
        restored=sample.restored[0, 0].cpu().numpy(),
        target=sample.target[0, 0].cpu().numpy(),
    )


def report_progress(output, tag, completed, total, seconds, row):
    """Write progress JSON and display the latest image metrics."""
    progress = dict(phase=tag, completed=completed, total=total, seconds=seconds)
    image_io.save_json(output / "status.json", progress)
    print(
        f"[{tag}] {completed}/{total}  PSNR: {row['psnr_y']:.4f}  "
        f"SSIM: {row['ssim_y']:.4f}  Elapsed: {seconds:.1f}s",
        flush=True,
    )


def save_summary(destination, tag, result):
    """Write summary JSON and display aggregate scores."""
    image_io.save_json(destination / "summary.json", result)
    print(
        f"[{tag}] Average PSNR: {result['psnr_y']:.4f}  "
        f"SSIM: {result['ssim_y']:.4f}  Time: {result['seconds']:.1f}s",
        flush=True,
    )
