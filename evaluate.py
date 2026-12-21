"""Evaluate saved weights using the same full-frame pipeline as training."""

import argparse
import pathlib



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", type=pathlib.Path, help="Override evaluation.checkpoint in YAML")
    parser.add_argument("--output", type=pathlib.Path, help="Override evaluation.output in YAML")
    parser.add_argument("--allow-cross-mode", action="store_true",
                        help="Evaluate real-trained weights in sim mode or vice versa")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    from experiment import green
    return green.evaluate(args)


if __name__ == "__main__":
    main()
