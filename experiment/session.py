"""Train the FHD baseline from a small user YAML configuration."""

import json

import torch

from data import image_io, sampling
from experiment import checkpoint
from model import pipeline
from training import trainer


def prepare_runner(args, config, images, splits, bank, output):
    """Create or resume one run, retaining the same files and checkpoint order."""
    state = None
    if args.resume:
        state = checkpoint.load_checkpoint(output / "latest.pt")
        protocol = json.loads((output / "selection_protocol.json").read_text())
    else:
        protocol = sampling.prepare_protocol(splits, images, config.crop_size)
        image_io.save_json(output / "selection_protocol.json", protocol)
        image_io.save_json(output / "resolved_config.json", config.record())
        (output / "config.yml").write_text(args.config.read_text())
    if not protocol["validation"]:
        raise ValueError("validation is empty; checkpoint selection is undefined")
    model = pipeline.ReconstructionPipeline(bank, args.device, config)
    runner = trainer.Trainer(model, images, config, protocol, output, state)
    return runner, model


def initialize_weights(runner, model, path, config):
    """Existing weights-only initialization, including configured alpha reset."""
    checkpoint.load_weights(model, checkpoint.load_checkpoint(path))
    with torch.no_grad():
        model.deblur.alpha.fill_(config.alpha_init)
    runner.initialization["weights_source"] = str(path.resolve())
    runner.initialization["alpha_reset"] = config.alpha_init
    runner.initialization["kind"] = "weights_only_new_optimizer"
    runner.initialization["predictor_sha256"] = checkpoint.model_digest(model.predictor)
    runner.initialization["deblur_sha256"] = checkpoint.model_digest(model.deblur)
    # Scratch calibration no longer describes the loaded predictor.
    runner.initialization.pop("mask_calibration", None)


def record_environment(runner, model, output):
    """Serialize initialization and execution metadata."""
    image_io.save_json(output / "initialization.json", runner.initialization)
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


def print_start(args, config, protocol, model, output):
    """Display the resolved run configuration."""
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


def run_smoke(runner, config, output):
    """Run exactly one existing training update and save its artifacts."""
    protocol = runner.protocol
    plan = sampling.epoch_plan(
        protocol["train"],
        protocol["train_psfs"],
        config.seed,
        runner.epoch,
        config.crop_size,
        layout=config.layout,
    )
    items = plan[runner.next_sample : runner.next_sample + config.batch_size]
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
