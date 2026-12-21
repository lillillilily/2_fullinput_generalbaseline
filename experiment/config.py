"""Small user-facing YAML configuration; fixed math lives in its modules."""

import dataclasses
import math
import pathlib

import yaml

from data.layout import ImageLayout

ROOT = pathlib.Path(__file__).resolve().parents[1]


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
        record["restoration_architecture"] = "full_anchored_v1"
        # Keep the native-coordinate checkpoint record convention.
        if self.psf_coordinate_mapping == "native":
            record.pop("psf_coordinate_mapping")
        return record


def load_config(path: pathlib.Path) -> ExperimentConfig:
    """Read YAML, resolve its paths, and validate one experiment."""
    path = pathlib.Path(path).resolve()
    with path.open() as stream:
        raw = yaml.safe_load(stream)
    _check_keys(raw)
    result = ExperimentConfig(
        name=raw["name"],
        seed=raw["seed"],
        **_input_settings(raw, path.parent),
        **_network_settings(raw),
        **_training_settings(raw),
        log_interval=raw["logger"]["log_interval"],
        checkpoint_interval=raw["logger"]["checkpoint_interval"],
    )
    _validate(result)
    return result


def _input_settings(raw: dict, directory: pathlib.Path) -> dict:
    """Resolve IO paths relative to the YAML, never the current directory."""
    source = raw["psf"]["source"]
    return dict(
        data_root=(directory / raw["data"]["root"]).resolve(),
        protocol_dir=(directory / raw["data"]["protocol"]).resolve(),
        psf_root=(directory / raw["psf"]["root"]).resolve(),
        output_root=(directory / raw["output"]["root"]).resolve(),
        source=source,
        image_size_hw=tuple(raw["data"].get("image_size_hw", [1080, 1920])),
        psf_format=raw["psf"].get(
            "format", "lab_response" if source == "lab" else "png"
        ),
        psf_coordinate_mapping=raw["psf"].get("coordinate_mapping", "native"),
    )


def _network_settings(raw: dict) -> dict:
    padding = raw["network"].get("input_padding", {})
    deblur = raw["network"]["deblur"]
    return dict(
        predictor_width=raw["network"]["predictor"]["width"],
        deblur_width=deblur["width"],
        deblur_blocks=deblur["deep_blocks"],
        capture_count=deblur.get("capture_count", 0),
        alpha_init=float(deblur.get("alpha_init", 0.0)),
        padding_multiple=padding.get("multiple", 8),
        padding_placement=padding.get("placement", "symmetric"),
        padding_mode=padding.get("mode", "reflect"),
        deblur_precision=raw["runtime"]["deblur_precision"],
        activation_checkpointing=raw["runtime"]["activation_checkpointing"],
    )


def _training_settings(raw: dict) -> dict:
    train = raw["train"]
    optimizer = train["optimizer"]
    return dict(
        epochs=train["epochs"],
        crop_size=train["crop_size"],
        batch_size=train["batch_size"],
        learning_rate=float(optimizer["lr"]),
        betas=tuple(optimizer["betas"]),
        weight_decay=float(optimizer["weight_decay"]),
        optimizer_eps=float(optimizer["eps"]),
        min_learning_rate=float(train["scheduler"]["eta_min"]),
        grad_clip=float(train["grad_clip"]),
        loss_weight=float(train["loss"]["weight"]),
    )


ALLOWED_KEYS = {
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

NESTED_KEYS = {
    ("network", "predictor"): {"width"},
    ("network", "deblur"): {
        "width",
        "deep_blocks",
        "capture_count",
        "alpha_init",
    },
    ("network", "input_padding"): {"multiple", "placement", "mode"},
    ("train", "optimizer"): {"lr", "betas", "weight_decay", "eps"},
    ("train", "scheduler"): {"eta_min"},
    ("train", "loss"): {"weight"},
}


def _check_keys(raw):
    """Reject misspelled YAML keys instead of silently ignoring them."""
    unknown = set(raw) - {"name", "seed", *ALLOWED_KEYS}
    for group, keys in ALLOWED_KEYS.items():
        unknown.update(f"{group}.{k}" for k in set(raw[group]) - keys)
    for (group, key), keys in NESTED_KEYS.items():
        unknown.update(
            f"{group}.{key}.{k}" for k in set(raw[group].get(key, {})) - keys
        )
    if unknown:
        raise ValueError(f"Unknown YAML settings: {sorted(unknown)}")


def _validate(config: ExperimentConfig) -> None:
    _validate_source(config)
    _validate_capture(config)
    _validate_layout(config)
    _validate_network(config)
    _validate_optimizer(config)


def _validate_source(config: ExperimentConfig) -> None:
    if config.source not in ("lab", "zemax"):
        raise ValueError("psf.source must be lab or zemax")
    if config.psf_coordinate_mapping not in ("native", "scale_nodes"):
        raise ValueError("psf.coordinate_mapping must be native or scale_nodes")
    if config.psf_coordinate_mapping == "scale_nodes" and config.source != "lab":
        raise ValueError("scale_nodes currently supports Lab PSFs only")


def _validate_capture(config: ExperimentConfig) -> None:
    if config.epochs < 1 or config.batch_size < 1 or config.learning_rate <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    if type(config.capture_count) is not int or config.capture_count not in (
        0,
        1,
        2,
    ):
        raise ValueError("Simulator capture_count must be 0, 1 or 2")
    if not math.isfinite(config.alpha_init):
        raise ValueError("alpha_init must be finite")


def _validate_layout(config: ExperimentConfig) -> None:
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


def _validate_network(config: ExperimentConfig) -> None:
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


def _validate_optimizer(config: ExperimentConfig) -> None:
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
        raise ValueError("eta_min must be between zero and initial learning rate")
    if config.deblur_precision not in ("float32", "bfloat16"):
        raise ValueError("deblur_precision must be float32 or bfloat16")
    if not isinstance(config.activation_checkpointing, bool):
        raise ValueError("activation_checkpointing must be a YAML boolean")
    if min(config.log_interval, config.checkpoint_interval) < 1:
        raise ValueError("Logger intervals must be positive")
