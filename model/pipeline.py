"""Connect prediction, optical capture and restoration without owning training."""

import dataclasses

import torch

from data import imaging
from diff_capture import capture, psf
from model import deblur, predictor
from model.archs import mask, training


@dataclasses.dataclass
class Prediction:
    """Live outputs: keep shared features and the mask connected to autograd."""

    logits: torch.Tensor
    mask: torch.Tensor
    soft_mask: torch.Tensor
    features: tuple[torch.Tensor, ...]


class ReconstructionPipeline:
    """Explicit composition of independent modules; no optimizer or file IO."""

    def __init__(self, bank: psf.PSFBank, device, config):
        self.device = torch.device(device)
        self.geometry = bank.geometry
        self.layout = config.layout
        self.psf_format = config.psf_format
        self.psf_coordinate_mapping = config.psf_coordinate_mapping
        if self.geometry.image_size != self.layout.image_size:
            raise ValueError("PSF geometry and input image size disagree")
        self.network_geometry = dataclasses.replace(
            bank.geometry,
            image_size=self.layout.canvas_size,
            field_size=bank.geometry.image_size,
            offset_yx=self.layout.offset_yx,
        )
        self.amp = (
            torch.bfloat16 if config.deblur_precision == "bfloat16" else None
        )
        self.predictor = predictor.FHDPredictor(
            width=config.predictor_width, geometry=self.network_geometry
        ).to(device)
        self.capture_count = config.capture_count
        self.deblur = deblur.FullAnchoredDeblur(
            alpha_init=config.alpha_init,
            width=config.deblur_width,
            deep_blocks=config.deblur_blocks,
            geometry=self.network_geometry,
        ).to(device)
        training.set_padding(self.predictor, "reflect")
        training.set_padding(self.deblur, "zeros")
        self.capture = capture.CaptureSimulator(bank).to(device).eval()
        self.capture.psf.psf_maps.copy_(
            torch.round(self.capture.psf.psf_maps * 255) / 255
        )
        self.psf_index = {number: i for i, number in enumerate(bank.numbers)}
        self.zero = torch.zeros((1, 2), dtype=torch.long, device=device)

    def predict_pattern(
        self, preview, condition, prepared_psf=None
    ) -> Prediction:
        """Run the FP32 predictor and global exact-half sigmoid STE mask."""
        kwargs = {} if prepared_psf is None else {"prepared_psf": prepared_psf}
        logits, features = self.predictor.forward_with_features(
            self.layout.pad(preview), condition, **kwargs
        )
        # Rank only physical pixels so padding cannot change the 50% duty cycle.
        logits = self.layout.unpad(logits)
        hard, soft = mask.binary_mask(logits, 1.0, True)
        return Prediction(logits, hard, soft, features)

    def reconstruct(self, context, origins, ids, pattern, condition):
        """Return unclamped FP32 YCbCr; context includes a 12px reflect halo."""
        pair = capture.crop_pair(
            pattern, origins, context.shape[-2:], psf.RADIUS
        )
        # Full uses the same optical blur and Q8 -> YCbCr conversion as captures.
        # Do not add quantized complementary captures to synthesize the anchor.
        full = self.capture_full(context, origins, ids)
        captures, masks = None, None
        if self.capture_count:
            captures, _, _ = self.capture(context, origins, ids, pair)
            captures = captures[:, : self.capture_count]
            masks = pair[
                :,
                : self.capture_count,
                :,
                psf.RADIUS : -psf.RADIUS,
                psf.RADIUS : -psf.RADIUS,
            ]
        network_origins = self.layout.network_origins(origins)
        full_frame = tuple(full.shape[-2:]) == self.geometry.image_size
        if full_frame:
            if bool((origins != 0).any()):
                raise ValueError(
                    "Full-frame capture must have physical origin zero"
                )
            return self.restore_full_frame(
                full, condition, captures=captures, masks=masks
            )
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp or torch.bfloat16,
            enabled=self.amp is not None,
        ):
            output = self.deblur(
                full,
                condition,
                captures=captures,
                masks=masks,
                origins=network_origins,
            )
        return output.float()

    def capture_full(self, context, origins, ids):
        """Use existing optical formation for an unmasked observation."""
        return imaging.gray_to_ycbcr(self.capture.psf(context, origins, ids))

    def restore_full_frame(
        self, full, condition, captures=None, masks=None, prepared_psf=None
    ):
        """Restore physical YCbCr Full + N captures with aligned actual masks.

        Padding is applied identically to every image and mask; the model
        constructs its all-ones Full mask on the resulting canvas.
        """
        if (captures is None) != (masks is None):
            raise ValueError("captures and masks must be provided together")
        # Empty streams are equivalent to None, including on padded QFHD input.
        if (
            captures is not None
            and captures.ndim == 5
            and captures.shape[1] == 0
        ):
            if captures.shape != (
                len(full),
                0,
                3,
                *full.shape[-2:],
            ) or masks.shape != (len(full), 0, 1, *full.shape[-2:]):
                raise ValueError("Empty capture/mask shape mismatch")
            captures = masks = None
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp or torch.bfloat16,
            enabled=self.amp is not None,
        ):
            output = self.deblur(
                self.layout.pad(full),
                condition,
                captures=(
                    None if captures is None else self.layout.pad(captures)
                ),
                masks=None if masks is None else self.layout.pad(masks),
                origins=self.zero.expand(len(full), -1),
                prepared_psf=prepared_psf,
            )
        return self.layout.unpad(output).float()

    def initialize_pattern(self, preview, condition):
        return self.predictor.initialize_spatial_mask(
            self.layout.pad(preview), condition, layout=self.layout
        )

    def train(self):
        """Set learned networks to training mode."""
        self.predictor.train()
        self.deblur.train()

    def eval(self):
        """Set learned networks to evaluation mode."""
        self.predictor.eval()
        self.deblur.eval()
