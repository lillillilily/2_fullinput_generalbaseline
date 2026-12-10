"""Atomic checkpoints, resolved config identity and network weight loading."""

import hashlib
import json
import pathlib

import torch


def model_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def config_digest(config):
    """Retain config and Lab coordinate verification; no new asset hashing."""
    payload = config.record()
    if config.psf_format == "lab_kernel_npz":
        payload["lab_node_protocol_sha256"] = hashlib.sha256(
            (config.psf_root / "protocol.json").read_bytes()
        ).hexdigest()
    elif config.source == "lab":
        payload["lab_input_protocol_sha256"] = hashlib.sha256(
            (config.psf_root / "input_protocol.json").read_bytes()
        ).hexdigest()
        response_protocol = config.psf_root / "response_protocol.json"
        if response_protocol.is_file():
            payload["lab_response_protocol_sha256"] = hashlib.sha256(
                response_protocol.read_bytes()
            ).hexdigest()
        payload["lab_response_loader_version"] = 2
    elif config.psf_format == "float32_tiff":
        payload["zemax_protocol_sha256"] = hashlib.sha256(
            (config.psf_root / "protocol.json").read_bytes()
        ).hexdigest()
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()


def load_checkpoint(path: pathlib.Path) -> dict:
    """Load tensors onto CPU without deserializing arbitrary Python objects."""
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def load_weights(pipeline, state):
    """Load unchanged predictor/deblur state-dict keys."""
    saved = state.get("config", {})
    if saved.get("restoration_architecture") != "full_anchored_v1":
        raise ValueError(
            "Legacy checkpoint cannot resume FullAnchoredDeblur; explicitly migrate "
            "compatible weights and initialize a new optimizer."
        )
    expected = {
        "image_size_hw": pipeline.layout.image_size,
        "padding_multiple": pipeline.layout.multiple,
        "padding_placement": pipeline.layout.placement,
        "padding_mode": pipeline.layout.mode,
        "psf_format": pipeline.psf_format,
        "psf_coordinate_mapping": pipeline.psf_coordinate_mapping,
    }
    defaults = {
        "image_size_hw": (1080, 1920),
        "padding_multiple": 8,
        "padding_placement": "symmetric",
        "padding_mode": "reflect",
        "psf_format": (
            "lab_response" if pipeline.geometry.method == "lab_shot" else "png"
        ),
        "psf_coordinate_mapping": "native",
    }
    for key, value in expected.items():
        actual = saved.get(key, defaults[key])
        if key == "image_size_hw":
            actual = tuple(actual)
        if actual != value:
            raise ValueError(f"Checkpoint input protocol differs: {key}")
    pipeline.predictor.load_state_dict(state["predictor"], strict=True)
    pipeline.deblur.load_state_dict(state["deblur"], strict=True)
