"""Train the FHD baseline from a small user YAML configuration."""

import argparse
import json
import pathlib

import torch

import checkpoint
import option as configuration
import trainer_fusion_v3 as trainer
import v3_runtime as runtime
from data import dataset, image_io, sampling
from diff_capture import psf
from model import pipeline


def main():
    """Resolve inputs and run training; numerical work belongs to the package."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=configuration.ROOT / "configs/lab.yml",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-weights",
        type=pathlib.Path,
        help="Initialize from a FullAnchored checkpoint with a NEW optimizer; reset alpha to config",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run and save one optimizer update"
    )
    args = parser.parse_args()
    if args.resume and args.init_weights:
        parser.error("--resume and --init-weights are mutually exclusive")
    config = configuration.load_config(args.config)
    runtime.configure_runtime(config.seed)
    images = dataset.SharpDataset(config.data_root, config.image_size_hw)
    splits = sampling.SamplingProtocol(config.protocol_dir, config.source)
    bank = psf.load_bank(config, splits.psf_numbers)
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=args.resume)
    with runtime.run_lock(output):
        state = None
        if args.resume:
            state = checkpoint.load_checkpoint(output / "latest.pt")
            protocol = json.loads(
                (output / "selection_protocol.json").read_text()
            )
        else:
            protocol = sampling.prepare_protocol(
                splits, images, config.crop_size
            )
            image_io.save_json(output / "selection_protocol.json", protocol)
            image_io.save_json(output / "resolved_config.json", config.record())
            (output / "config.yml").write_text(args.config.read_text())
        if not protocol["validation"]:
            raise ValueError(
                "validation is empty; checkpoint selection is undefined"
            )
        model = pipeline.ReconstructionPipeline(bank, args.device, config)
        runner = trainer.Trainer(model, images, config, protocol, output, state)
        if args.init_weights is not None:
            checkpoint.load_weights(
                model, checkpoint.load_checkpoint(args.init_weights)
            )
            with torch.no_grad():
                model.deblur.alpha.fill_(config.alpha_init)
            runner.initialization["weights_source"] = str(
                args.init_weights.resolve()
            )
            runner.initialization["alpha_reset"] = config.alpha_init
            runner.initialization["kind"] = "weights_only_new_optimizer"
            runner.initialization["predictor_sha256"] = checkpoint.model_digest(
                model.predictor
            )
            runner.initialization["deblur_sha256"] = checkpoint.model_digest(
                model.deblur
            )
            # Scratch calibration no longer describes the loaded predictor.
            runner.initialization.pop("mask_calibration", None)
        del state
        image_io.save_json(
            output / "initialization.json", runner.initialization
        )
        image_io.save_json(
            output / "environment.json",
            {
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "device": str(model.device),
                "gpu": (
                    torch.cuda.get_device_name(model.device)
                    if model.device.type == "cuda"
                    else None
                ),
            },
        )
        print(
            f"Training {'resumed' if args.resume else 'from scratch'}\n"
            f"Image HxW: {config.image_size_hw}; network: {config.layout.canvas_size}\n"
            f"Run: {output}\n"
            f"PSF: {config.source}  Train pool: {protocol['train_psfs']}\n"
            f"Images: train={len(protocol['train'])}, "
            f"eval={len(protocol['validation'])}, test={len(protocol['test'])}\n"
            f"Crop: {config.crop_size}  Effective batch: {config.batch_size}  "
            f"Epochs: {config.epochs}\n"
            f"Precision: predictor=float32, deblur={config.deblur_precision}",
            flush=True,
        )
        runner.open_writer()
        try:
            if args.smoke:
                plan = sampling.epoch_plan(
                    protocol["train"],
                    protocol["train_psfs"],
                    config.seed,
                    runner.epoch,
                    config.crop_size,
                    layout=config.layout,
                )
                items = plan[
                    runner.next_sample : runner.next_sample + config.batch_size
                ]
                values = runner.train_step(items)
                runner.next_sample += len(items)
                runner.save("latest.pt")
                image_io.save_json(output / "smoke.json", values)
                print(
                    f"[Smoke] Update: {runner.updates}  "
                    f"Loss: {values['loss']:.6f}  LR: {values['lr']:.3e}\n"
                    f"Checkpoint: {output / 'latest.pt'}",
                    flush=True,
                )
            else:
                runner.fit()
        finally:
            runner.close_writer()


if __name__ == "__main__":
    main()
