"""Evaluate saved weights using the same full-frame pipeline as training."""

import argparse
import pathlib

import checkpoint
import evaluator
import option as configuration
import v3_runtime as runtime
from data import dataset, image_io, sampling
from diff_capture import psf
from model import pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = configuration.load_config(args.config)
    runtime.configure_runtime(config.seed)
    images = dataset.SharpDataset(config.data_root, config.image_size_hw)
    splits = sampling.SamplingProtocol(config.protocol_dir, config.source)
    protocol = sampling.prepare_protocol(splits, images, config.crop_size)
    model = pipeline.ReconstructionPipeline(
        psf.load_bank(config, splits.psf_numbers), args.device, config
    )
    state = checkpoint.load_checkpoint(args.checkpoint)
    if state.get("psf_method") != model.geometry.method:
        raise ValueError("Checkpoint and evaluation PSF source differ")
    checkpoint.load_weights(model, state)
    del state
    args.output.mkdir(parents=True, exist_ok=False)
    image_io.save_json(args.output / "resolved_config.json", config.record())
    runner = evaluator.Evaluator(model, images, protocol, args.output)
    runner.evaluate("test", protocol["test"], protocol["test_psfs"], "test")


if __name__ == "__main__":
    main()
