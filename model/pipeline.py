"""Connect prediction, optical capture and restoration without owning training."""

import dataclasses

import torch

from data import imaging
from diff_capture import capture, psf
from model import deblur, predictor
from model.archs import mask, training


@dataclasses.dataclass
class Prediction:
    """Pattern outputs used for capture formation and visualization."""

    logits: torch.Tensor
    mask: torch.Tensor
    soft_mask: torch.Tensor


@dataclasses.dataclass
class CapturedObservations:
    """Stage 2 output: physical YCbCr Full [B,3,H,W] and optional N streams."""

    full: torch.Tensor
    captures: torch.Tensor | None
    masks: torch.Tensor | None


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
        self.amp = torch.bfloat16 if config.deblur_precision == "bfloat16" else None
        self._build_networks(config, device)
        self._build_capture(bank, device)

    def _build_networks(self, config, device) -> None:
        """Construct trainable stages 1 and 3 without changing parameter names."""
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

    def _build_capture(self, bank: psf.PSFBank, device) -> None:
        """Construct fixed optical stage 2 using existing Q8 conditions."""
        self.capture = capture.CaptureSimulator(bank).to(device).eval()
        self.capture.psf.psf_maps.copy_(
            torch.round(self.capture.psf.psf_maps * 255) / 255
        )
        self.psf_index = {number: i for i, number in enumerate(bank.numbers)}
        self.zero = torch.zeros((1, 2), dtype=torch.long, device=device)

    def predict_pattern(self, preview, condition, prepared_psf=None) -> Prediction:
        """Stage 1: preview [B,1,H,W] -> logits, hard mask and soft mask."""
        kwargs = {} if prepared_psf is None else {"prepared_psf": prepared_psf}
        logits = self.predictor(self.layout.pad(preview), condition, **kwargs)
        # Rank only physical pixels so padding cannot change the 50% duty cycle.
        logits = self.layout.unpad(logits)
        hard, soft = mask.binary_mask(logits)
        return Prediction(logits, hard, soft)

    def reconstruct(self, context, origins, ids, pattern, condition):
        """Compose stages 2 -> 3 after stage 1 has supplied the pattern."""
        observations = self.form_captures(context, origins, ids, pattern)
        return self.restore_captures(observations, condition, origins)

    def form_captures(
        self,
        context: torch.Tensor,
        origins: torch.Tensor,
        ids: torch.Tensor,
        pattern: torch.Tensor | None,
    ) -> CapturedObservations:
        """Stage 2: gray halo [B,1,H+2r,W+2r] -> physical observations.

        Full is blurred and Q8-converted independently, never summed from
        already quantized pattern captures. N=0 skips pattern formation.
        """
        full = self.capture_full(context, origins, ids)
        if not self.capture_count:
            return CapturedObservations(full, None, None)
        pair = capture.crop_pair(pattern, origins, context.shape[-2:], psf.RADIUS)
        captures, _, _ = self.capture(context, origins, ids, pair)
        masks = pair[
            :,
            : self.capture_count,
            :,
            psf.RADIUS : -psf.RADIUS,
            psf.RADIUS : -psf.RADIUS,
        ]
        return CapturedObservations(full, captures[:, : self.capture_count], masks)

    def restore_captures(
        self,
        observations: CapturedObservations,
        condition: torch.Tensor,
        origins: torch.Tensor,
    ) -> torch.Tensor:
        """Stage 3: Full + N observations -> unclamped FP32 YCbCr [B,3,H,W]."""
        if tuple(observations.full.shape[-2:]) == self.geometry.image_size:
            if bool((origins != 0).any()):
                raise ValueError("Full-frame capture must have physical origin zero")
            return self.restore_full_frame(
                observations.full, condition, observations.captures, observations.masks
            )
        return self._restore(
            observations, condition, self.layout.network_origins(origins)
        )

    def _restore(self, observations, condition, origins, prepared_psf=None):
        """Execute the restoration network under the configured precision."""
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp or torch.bfloat16,
            enabled=self.amp is not None,
        ):
            output = self.deblur(
                observations.full,
                condition,
                captures=observations.captures,
                masks=observations.masks,
                origins=origins,
                prepared_psf=prepared_psf,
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
        if captures is not None and captures.ndim == 5 and captures.shape[1] == 0:
            captures = masks = None
        observations = CapturedObservations(
            self.layout.pad(full),
            None if captures is None else self.layout.pad(captures),
            None if masks is None else self.layout.pad(masks),
        )
        output = self._restore(
            observations, condition, self.zero.expand(len(full), -1), prepared_psf
        )
        return self.layout.unpad(output)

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
