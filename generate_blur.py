"""Generate dataset Q8 captures or blur a single float32 DAT in native DN."""

import argparse
import hashlib
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import option as configuration
import v3_runtime as runtime
from data import dataset, image_io, sampling
from diff_capture import capture, psf


def blur_dat(config, input_path, output, device, number, median=None):
    """Apply shared spatial PSFs to linear DN; no capture Q8/Y conversion."""
    values = image_io.read_float32_dat(input_path, config.image_size_hw)
    source_median = float(np.median(values))
    scale = 1.0
    if median is not None:
        if not np.isfinite(median) or median <= 0 or source_median <= 0:
            raise ValueError(
                "Median target and source median must be positive and finite"
            )
        scale = median / source_median
        values = values * np.float32(scale)
    bank = psf.load_bank(config, (number,))
    simulator = capture.CaptureSimulator(bank).to(device)
    gray = torch.from_numpy(values).to(device)[None, None]
    with torch.inference_mode():
        result = (
            simulator.psf(
                F.pad(gray, (psf.RADIUS,) * 4, mode="reflect"),
                torch.zeros((1, 2), dtype=torch.long),
                torch.zeros(1, dtype=torch.long, device=device),
            )[0, 0]
            .cpu()
            .numpy()
        )
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite blur output")
    output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(values).save(
        output / "input_float32.tif", compression="tiff_deflate"
    )
    Image.fromarray(result).save(
        output / "blur_float32.tif", compression="tiff_deflate"
    )
    # Median-scaled images use a fixed 0..255 display; TIFFs remain unclipped.
    low, high = (
        (0.0, 255.0)
        if median is not None
        else (float(values.min()), float(values.max()))
    )
    span = max(high - low, np.finfo(np.float32).eps)
    images = []
    for name, array in (("input", values), ("blur", result)):
        preview = Image.fromarray(
            np.rint(np.clip((array - low) / span, 0, 1) * 255).astype(np.uint8)
        )
        preview.save(output / f"{name}_preview.png")
        images.append(preview)
    height, width = values.shape
    comparison = Image.new("RGB", (width * 2, height + 32), "white")
    for index, preview in enumerate(images):
        comparison.paste(preview, (index * width, 32))
    draw = ImageDraw.Draw(comparison)
    draw.text((8, 8), f"Input DN (display {low:.3f}..{high:.3f})", fill="black")
    draw.text(
        (width + 8, 8),
        "Blur: same 25x25 FHD kernels, Q-FHD node coordinates",
        fill="black",
    )
    comparison.save(output / "comparison.png")
    report = {
        "config": config.record(),
        "input": str(input_path.resolve()),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "input_format": "headerless little-endian float32, C row order",
        "shape_hw": list(values.shape),
        "psf_number": number,
        "application_first_node_yx": bank.geometry.first_node,
        "application_pitch_yx": bank.geometry.pitch,
        "kernel_shape_hw": list(bank.kernels.shape[-2:]),
        "grid_size_rc": bank.geometry.grid_size,
        "operation": "SpatialBlur in float32 DN, reflection boundary, sum-one kernels",
        "no_added_processing": [
            "black subtraction",
            "gamma",
            "Q8 quantization",
            "kernel resizing",
        ],
        "median_scaling": {
            "target": median,
            "source_median": source_median,
            "multiply_by": scale,
        },
        "input_median_dn": float(np.median(values)),
        "output_median_dn": float(np.median(result)),
        "input_range_dn": [float(values.min()), float(values.max())],
        "output_range_dn": [float(result.min()), float(result.max())],
        "input_mean_dn": float(values.mean()),
        "output_mean_dn": float(result.mean()),
        "change_rms_dn": float(np.sqrt(np.mean((result - values) ** 2))),
        "preview_range_dn": [low, high],
        "device": str(device),
    }
    image_io.save_json(output / "generation.json", report)
    print(f"Saved float32 DN blur and comparison: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--input",
        type=pathlib.Path,
        help="Single headerless float32 DAT matching image_size_hw; keeps native DN",
    )
    parser.add_argument(
        "--median",
        type=float,
        help="With --input, multiply DN to this input median; no clipping",
    )
    parser.add_argument(
        "--split", choices=("train", "eval", "test"), default="train"
    )
    parser.add_argument(
        "--psf",
        type=int,
        help="Use one PSF instead of the split's pool/assignments",
    )
    parser.add_argument(
        "--mask",
        type=pathlib.Path,
        help="Optional binary PNG matching image_size_hw; saves complementary captures",
    )
    args = parser.parse_args()
    config = configuration.load_config(args.config)
    runtime.configure_runtime(config.seed)
    if args.input is not None:
        if args.mask is not None:
            parser.error(
                "--input DAT applies blur directly; --mask is for dataset captures"
            )
        blur_dat(
            config,
            args.input,
            args.output,
            args.device,
            args.psf if args.psf is not None else 1,
            args.median,
        )
        return
    if args.median is not None:
        parser.error("--median requires --input DAT")
    images = dataset.SharpDataset(config.data_root, config.image_size_hw)
    splits = sampling.SamplingProtocol(config.protocol_dir, config.source)
    numbers = (args.psf,) if args.psf is not None else splits.psf_numbers
    simulator = capture.CaptureSimulator(psf.load_bank(config, numbers)).to(
        args.device
    )
    index = {number: i for i, number in enumerate(numbers)}
    names = splits.split_files(args.split)
    if args.psf is not None:
        jobs = [(name, args.psf) for name in names]
    elif args.split == "train":
        jobs = [
            (name, number)
            for name in names
            for number in splits.train_psf_pool()
        ]
    else:
        jobs = list(zip(names, splits.condition_psf_numbers(args.split, names)))
    origin = torch.zeros((1, 2), dtype=torch.long, device=args.device)
    pattern = image_io.read_u8(args.mask, args.device) if args.mask else None
    if pattern is not None and (
        pattern.shape != (1, 1, *config.image_size_hw)
        or not bool(((pattern == 0) | (pattern == 1)).all())
    ):
        raise ValueError(
            "mask must be binary grayscale PNG matching image_size_hw"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    if pattern is not None:
        image_io.save_image(args.output / "mask_00.png", pattern)
        image_io.save_image(args.output / "mask_01.png", 1 - pattern)
    with torch.inference_mode():
        for name, number in jobs:
            gray, _ = images.sample(name, args.device)
            ids = torch.tensor([index[number]], device=args.device)
            folder = args.output / f"psf{number}" / pathlib.Path(name).stem
            folder.mkdir(parents=True)
            preview = simulator.make_preview(gray, ids)
            image_io.save_image(folder / "preview.png", preview)
            if pattern is not None:
                context = F.pad(gray, (psf.RADIUS,) * 4, mode="reflect")
                pair = capture.crop_pair(
                    pattern, origin, context.shape[-2:], psf.RADIUS
                )
                observations, _, _ = simulator(context, origin, ids, pair)
                for i in range(2):
                    image_io.save_image(
                        folder / f"capture_{i:02d}.png",
                        (observations[:, i, :1] - 16 / 255) * (255 / 219),
                    )
    image_io.save_json(
        args.output / "generation.json",
        {
            "config": config.record(),
            "device": args.device,
            "split": args.split,
            "mask": str(args.mask) if args.mask else None,
            "count": len(jobs),
            "encoding": "raw grayscale uint8; apply Y conversion once after decoding",
        },
    )


if __name__ == "__main__":
    main()
