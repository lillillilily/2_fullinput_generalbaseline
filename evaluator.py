"""Full-frame Y evaluation and serialization; no optimizer or trainer inheritance."""

import csv
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

import metrics
from data import image_io
from diff_capture import psf as psf_data


class Evaluator:
    """Evaluate a reconstruction pipeline using the preserved split protocol."""

    def __init__(self, pipeline, dataset, protocol, output):
        self.pipeline = pipeline
        self.dataset = dataset
        self.protocol = protocol
        self.output = output

    @torch.inference_mode()
    def evaluate(self, split, names, psfs, tag):
        dest = self.output / tag
        dest.mkdir()
        self.pipeline.eval()
        rows = []
        started = time.monotonic()
        with (dest / "scores.csv").open("w", buffering=1) as stream:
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
            for i, (name, psf) in enumerate(zip(names, psfs)):
                tick = time.monotonic()
                gray, target = self.dataset.sample(name, self.pipeline.device)
                ids = torch.tensor(
                    [self.pipeline.psf_index[psf]], device=self.pipeline.device
                )
                preview = self.pipeline.capture.make_preview(gray, ids)
                condition = self.pipeline.capture.psf.condition(ids)
                prediction = self.pipeline.predict_pattern(preview, condition)
                mask, soft = prediction.mask, prediction.soft_mask
                if (
                    not bool(((mask == 0) | (mask == 1)).all())
                    or float(mask.mean()) != 0.5
                ):
                    raise RuntimeError("Binary 50% mask invariant failed")
                restored = self.pipeline.reconstruct(
                    F.pad(gray, (psf_data.RADIUS,) * 4, mode="reflect"),
                    self.pipeline.zero,
                    ids,
                    mask,
                    condition,
                )
                mse, psnr, ssim = metrics.metrics(restored[0, 0], target[0, 0])
                if not all(math.isfinite(v) for v in (mse, psnr, ssim)):
                    raise RuntimeError("Non-finite evaluation")
                row = dict(
                    filename=name,
                    psf_number=psf,
                    mse_y=mse,
                    psnr_y=psnr,
                    ssim_y=ssim,
                    open_fraction=float(mask.mean()),
                    seconds=time.monotonic() - tick,
                )
                writer.writerow(row)
                rows.append(row)
                if split == "test" or (split == "eval" and i < 2):
                    folder = dest / pathlib.Path(name).stem
                    folder.mkdir()
                    for label, tensor in [
                        ("mask", mask),
                        ("soft", soft),
                        ("restored", restored[:, 0]),
                        ("gt", target),
                        ("preview", preview),
                    ]:
                        image_io.save_image(folder / f"{label}.png", tensor)
                    # Full precision arrays let reports quantify errors without PNG clipping.
                    np.savez_compressed(
                        folder / "values.npz",
                        restored=restored[0, 0].cpu().numpy(),
                        target=target[0, 0].cpu().numpy(),
                    )
                if (i + 1) % 25 == 0 or i + 1 == len(names):
                    progress = dict(
                        phase=tag,
                        completed=i + 1,
                        total=len(names),
                        seconds=time.monotonic() - started,
                    )
                    image_io.save_json(self.output / "status.json", progress)
                    print(
                        f"[{tag}] {i + 1}/{len(names)}  "
                        f"PSNR: {psnr:.4f}  SSIM: {ssim:.4f}  "
                        f"Elapsed: {progress['seconds']:.1f}s",
                        flush=True,
                    )
        result = metrics.summary(rows)
        result["per_psf"] = {
            str(n): metrics.summary([r for r in rows if r["psf_number"] == n])
            for n in sorted(set(psfs))
        }
        result["seconds"] = time.monotonic() - started
        image_io.save_json(dest / "summary.json", result)
        print(
            f"[{tag}] Average PSNR: {result['psnr_y']:.4f}  "
            f"SSIM: {result['ssim_y']:.4f}  "
            f"Time: {result['seconds']:.1f}s",
            flush=True,
        )
        return result
