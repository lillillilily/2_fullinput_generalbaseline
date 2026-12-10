"""Small user-facing YAML configuration; fixed math lives in its modules."""

import dataclasses
import math
import pathlib

import yaml

from data.layout import ImageLayout

ROOT = pathlib.Path(__file__).resolve().parent


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    """Paths are resolved relative to the YAML file, independent of cwd."""

    name: str
    seed: int
    data_root: pathlib.Path
    protocol_dir: pathlib.Path
    psf_root: pathlib.Path
    source: str
    epochs: int
    crop_size: int
    batch_size: int
    learning_rate: float
    output_root: pathlib.Path
    predictor_width: int = 16
    deblur_width: int = 64
    deblur_blocks: int = 28
    restoration_architecture: str = "full_anchored_v1"
    capture_count: int = 0
    alpha_init: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.0
    optimizer_eps: float = 1e-8
    min_learning_rate: float = 1e-6
    grad_clip: float = 1.0
    loss_weight: float = 1.0
    deblur_precision: str = "float32"
    activation_checkpointing: bool = True
    log_interval: int = 10
    checkpoint_interval: int = 100
    image_size_hw: tuple[int, int] = (1080, 1920)
    psf_format: str = "png"
    psf_coordinate_mapping: str = "native"
    padding_multiple: int = 8
    padding_placement: str = "symmetric"
    padding_mode: str = "reflect"

    @property
    def layout(self):
        return ImageLayout(
            self.image_size_hw,
            self.padding_multiple,
            self.padding_placement,
            self.padding_mode,
        )

    @property
    def output_dir(self) -> pathlib.Path:
        return self.output_root / self.name

    def record(self) -> dict:
        """Return the resolved configuration for run records and resume."""
        record = {
            k: str(v) if isinstance(v, pathlib.Path) else v
            for k, v in dataclasses.asdict(self).items()
        }
        # Keep identities of existing native-geometry checkpoints unchanged.
        if self.psf_coordinate_mapping == "native":
            record.pop("psf_coordinate_mapping")
        return record


def load_config(path: pathlib.Path) -> ExperimentConfig:
    """Read the experiment YAML, rejecting unknown user settings."""
    path = pathlib.Path(path).resolve()
    with path.open() as stream:
        raw = yaml.safe_load(stream)
    _check_keys(raw)

    def resolve(value):
        return (path.parent / value).resolve()

    optimizer = raw["train"]["optimizer"]
    schedule = raw["train"]["scheduler"]
    loss = raw["train"]["loss"]
    padding = raw["network"].get("input_padding", {})
    if (optimizer["type"], schedule["type"], loss["type"]) != (
        "AdamW",
        "CosineAnnealingLR",
        "MSE",
    ):
        raise ValueError("This baseline uses AdamW / CosineAnnealingLR / MSE")
    result = ExperimentConfig(
        name=raw["name"],
        seed=raw["seed"],
        data_root=resolve(raw["data"]["root"]),
        protocol_dir=resolve(raw["data"]["protocol"]),
        psf_root=resolve(raw["psf"]["root"]),
        source=raw["psf"]["source"],
        epochs=raw["train"]["epochs"],
        crop_size=raw["train"]["crop_size"],
        batch_size=raw["train"]["batch_size"],
        learning_rate=float(optimizer["lr"]),
        output_root=resolve(raw["output"]["root"]),
        predictor_width=raw["network"]["predictor"]["width"],
        deblur_width=raw["network"]["deblur"]["width"],
        deblur_blocks=raw["network"]["deblur"]["deep_blocks"],
        capture_count=raw["network"]["deblur"].get("capture_count", 0),
        alpha_init=float(raw["network"]["deblur"].get("alpha_init", 0.0)),
        betas=tuple(optimizer["betas"]),
        weight_decay=float(optimizer["weight_decay"]),
        optimizer_eps=float(optimizer["eps"]),
        min_learning_rate=float(schedule["eta_min"]),
        grad_clip=float(raw["train"]["grad_clip"]),
        loss_weight=float(loss["weight"]),
        deblur_precision=raw["runtime"]["deblur_precision"],
        activation_checkpointing=raw["runtime"]["activation_checkpointing"],
        log_interval=raw["logger"]["log_interval"],
        checkpoint_interval=raw["logger"]["checkpoint_interval"],
        image_size_hw=tuple(raw["data"].get("image_size_hw", [1080, 1920])),
        psf_format=raw["psf"].get(
            "format", "lab_response" if raw["psf"]["source"] == "lab" else "png"
        ),
        psf_coordinate_mapping=raw["psf"].get("coordinate_mapping", "native"),
        padding_multiple=padding.get("multiple", 8),
        padding_placement=padding.get("placement", "symmetric"),
        padding_mode=padding.get("mode", "reflect"),
    )
    _validate(config=result)
    return result


def _check_keys(raw):
    """Reject misspelled YAML keys instead of silently ignoring them."""
    allowed = {
        "data": {"root", "protocol", "image_size_hw"},
        "psf": {"source", "root", "format", "coordinate_mapping"},
        "network": {"predictor", "deblur", "input_padding"},
        "train": {
            "epochs",
            "crop_size",
            "batch_size",
            "optimizer",
            "scheduler",
            "loss",
            "grad_clip",
        },
        "runtime": {"deblur_precision", "activation_checkpointing"},
        "logger": {"log_interval", "checkpoint_interval"},
        "output": {"root"},
    }
    unknown = set(raw) - {"name", "seed", *allowed}
    for group, keys in allowed.items():
        unknown.update(f"{group}.{k}" for k in set(raw[group]) - keys)
    nested = {
        ("network", "predictor"): {"width"},
        ("network", "deblur"): {
            "width",
            "deep_blocks",
            "capture_count",
            "alpha_init",
        },
        ("network", "input_padding"): {"multiple", "placement", "mode"},
        ("train", "optimizer"): {"type", "lr", "betas", "weight_decay", "eps"},
        ("train", "scheduler"): {"type", "eta_min"},
        ("train", "loss"): {"type", "weight"},
    }
    for (group, key), keys in nested.items():
        unknown.update(
            f"{group}.{key}.{k}" for k in set(raw[group].get(key, {})) - keys
        )
    if unknown:
        raise ValueError(f"Unknown YAML settings: {sorted(unknown)}")


def _validate(config):
    """Check constraints required by the FHD networks and optimizer."""
    if config.source not in ("lab", "zemax"):
        raise ValueError("psf.source must be lab or zemax")
    if config.psf_coordinate_mapping not in ("native", "scale_nodes"):
        raise ValueError("psf.coordinate_mapping must be native or scale_nodes")
    if (
        config.psf_coordinate_mapping == "scale_nodes"
        and config.source != "lab"
    ):
        raise ValueError("scale_nodes currently supports Lab PSFs only")
    if config.epochs < 1 or config.batch_size < 1 or config.learning_rate <= 0:
        raise ValueError(
            "epochs, batch_size and learning_rate must be positive"
        )
    if type(config.capture_count) is not int or config.capture_count not in (
        0,
        1,
        2,
    ):
        raise ValueError("Simulator capture_count must be 0, 1 or 2")
    if not math.isfinite(config.alpha_init):
        raise ValueError("alpha_init must be finite")
    if config.capture_count and config.alpha_init == 0:
        raise ValueError("Joint pattern training requires nonzero alpha_init")
    layout = config.layout
    if (
        config.crop_size <= 0
        or config.crop_size % 8
        or config.crop_size > min(config.image_size_hw)
    ):
        raise ValueError(
            "crop_size must fit the physical image and be a positive multiple of 8"
        )
    layout.crop_bounds(config.crop_size)
    formats = {
        "lab": {"lab_response", "lab_kernel_npz"},
        "zemax": {"png", "float32_tiff"},
    }
    if config.psf_format not in formats[config.source]:
        raise ValueError("PSF format is incompatible with the selected source")
    if (
        not config.name
        or pathlib.Path(config.name).name != config.name
        or config.name in (".", "..")
    ):
        raise ValueError("name must be a single experiment directory name")
    if (
        config.predictor_width < 1
        or config.deblur_width < 16
        or config.deblur_blocks < 1
    ):
        raise ValueError("Invalid network width or deep_blocks")
    if len(config.betas) != 2 or any(not 0 <= b < 1 for b in config.betas):
        raise ValueError("optimizer.betas must contain two values in [0, 1)")
    if (
        config.weight_decay < 0
        or config.optimizer_eps <= 0
        or config.grad_clip <= 0
        or config.loss_weight <= 0
    ):
        raise ValueError("Invalid optimizer / gradient clip / loss settings")
    if not 0 <= config.min_learning_rate <= config.learning_rate:
        raise ValueError(
            "eta_min must be between zero and initial learning rate"
        )
    if config.deblur_precision not in ("float32", "bfloat16"):
        raise ValueError("deblur_precision must be float32 or bfloat16")
    if not isinstance(config.activation_checkpointing, bool):
        raise ValueError("activation_checkpointing must be a YAML boolean")
    if min(config.log_interval, config.checkpoint_interval) < 1:
        raise ValueError("Logger intervals must be positive")
