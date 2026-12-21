"""Evaluation orchestration: three framework stages, metrics, then export."""

import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from diff_capture import psf
from evaluation import export, metrics


class Evaluator:
    """Run the shared framework with unchanged split and metric definitions."""

    def __init__(self, pipeline, dataset, protocol, output):
        self.pipeline = pipeline
        self.dataset = dataset
        self.protocol = protocol
        self.output = output
        self.policy = export.EvaluationPolicy()

    @torch.inference_mode()
    def evaluate(self, split, names, psfs, tag):
        """Evaluate a split and export the existing CSV/JSON/image artifacts."""
        destination = self.output / tag
        destination.mkdir()
        self.pipeline.eval()
        started = time.monotonic()
        with (destination / "scores.csv").open("w", buffering=1) as stream:
            rows = self._evaluate_images(
                split,
                names,
                psfs,
                tag,
                destination,
                export.score_writer(stream),
                started,
            )
        result = metrics.summary(rows)
        result["per_psf"] = {
            str(number): metrics.summary(
                [row for row in rows if row["psf_number"] == number]
            )
            for number in sorted(set(psfs))
        }
        result["seconds"] = time.monotonic() - started
        export.save_summary(destination, tag, result)
        return result

    def _evaluate_images(self, split, names, psfs, tag, destination, writer, started):
        rows = []
        for index, (name, number) in enumerate(zip(names, psfs)):
            tick = time.monotonic()
            sample = self._restore_sample(name, number)
            row = self._score_sample(name, number, sample, tick)
            writer.writerow(row)
            rows.append(row)
            if split == "test" or (
                split == "eval" and index < self.policy.validation_samples
            ):
                export.save_sample(destination / Path(name).stem, sample)
            if (index + 1) % self.policy.progress_interval == 0 or index + 1 == len(
                names
            ):
                export.report_progress(
                    self.output,
                    tag,
                    index + 1,
                    len(names),
                    time.monotonic() - started,
                    row,
                )
        return rows

    def _restore_sample(self, name: str, number: int) -> export.EvaluationSample:
        """Execute the same prediction -> capture -> restoration as training."""
        gray, target = self.dataset.sample(name, self.pipeline.device)
        ids = torch.tensor(
            [self.pipeline.psf_index[number]], device=self.pipeline.device
        )
        condition = self.pipeline.capture.psf.condition(ids)
        preview = mask = soft = None
        # Stage 1 — Pattern prediction (omitted for Full-only).
        if self.pipeline.capture_count:
            preview = self.pipeline.capture.make_preview(gray, ids)
            prediction = self.pipeline.predict_pattern(preview, condition)
            mask, soft = prediction.mask, prediction.soft_mask
        # Stage 2 — Capture formation in physical image coordinates.
        context = F.pad(gray, (psf.RADIUS,) * 4, mode="reflect")
        observations = self.pipeline.form_captures(
            context, self.pipeline.zero, ids, mask
        )
        # Stage 3 — Full-anchored restoration and output unpadding.
        restored = self.pipeline.restore_captures(
            observations, condition, self.pipeline.zero
        )
        return export.EvaluationSample(restored, target, mask, soft, preview)

    @staticmethod
    def _score_sample(name, number, sample, started):
        mse, psnr, ssim = metrics.metrics(sample.restored[0, 0], sample.target[0, 0])
        if not all(math.isfinite(value) for value in (mse, psnr, ssim)):
            raise RuntimeError("Non-finite evaluation")
        return dict(
            filename=name,
            psf_number=number,
            mse_y=mse,
            psnr_y=psnr,
            ssim_y=ssim,
            open_fraction=None if sample.mask is None else float(sample.mask.mean()),
            seconds=time.monotonic() - started,
        )
