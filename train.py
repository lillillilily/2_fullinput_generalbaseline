"""Train the FHD baseline from a small user YAML configuration."""

import argparse
import pathlib



def parse_args():
    """Parse the training command without loading data or creating output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "configs/train/real_full_mean.yml",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extend-schedule", action="store_true",
                        help="Allow a larger epoch count on resume, decaying from the saved learning rate")
    parser.add_argument(
        "--init-weights",
        type=pathlib.Path,
        help="Initialize from a Green checkpoint with a new optimizer",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run and save one optimizer update"
    )
    args = parser.parse_args()
    if args.extend_schedule and not args.resume:
        parser.error("--extend-schedule requires --resume")
    if args.resume and args.init_weights:
        parser.error("--resume and --init-weights are mutually exclusive")
    return args


def main():
    """Train or resume measured sensor-G restoration."""
    args = parse_args()
    from experiment import green
    return green.train(args)


if __name__ == "__main__":
    main()
