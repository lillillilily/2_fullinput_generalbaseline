"""Explicit, fixed-PSF full-frame inference; no cache in training/state_dict.

Create a new session after changing weights, precision, geometry or PSF. Only
image-independent attention features are retained. Images, masks and shared
image features are recomputed for every frame.
"""

import torch

from diff_capture import capture, psf


def _signature(pipeline):
    networks = (pipeline.predictor, pipeline.deblur)
    if any(module.training for net in networks for module in net.modules()):
        raise RuntimeError("Call pipeline.eval() before prepared inference")
    return (
        pipeline.amp,
        pipeline.layout,
        pipeline.network_geometry,
        tuple(
            (id(value), value._version, value.device, value.dtype)
            for net in networks
            for value in (*net.parameters(), *net.buffers())
        ),
    )


def _prepare(network, sheet, size, dtype, attentions):
    # Match the original sheet.to(preview/x) and autocast ordering exactly.
    kernel = network.psf(sheet.to(dtype=dtype), size)
    result = []
    for stage, attention in enumerate(attentions):
        result.append(attention.prepare_kernel(kernel))
        if stage < 2:
            kernel = network.kernel_down[stage](kernel)
    return tuple(result)


class FixedPSFInference:
    """Batch-one inference for one PSF; owns a bounded, explicit cache.

    Default pipeline evaluation and training remain uncached. Discard this
    object to release the cache. Do not mutate parameters through .data while
    a session is live; ordinary in-place updates/load_state_dict are detected.
    """

    @torch.inference_mode()
    def __init__(self, pipeline, psf_number):
        self.pipeline = pipeline
        self.psf_number = psf_number
        self._signature = _signature(pipeline)
        self._ids = torch.tensor(
            [pipeline.psf_index[psf_number]], device=pipeline.device
        )
        self._condition = pipeline.capture.psf.condition(self._ids).clone()
        size = pipeline.layout.canvas_size
        encoder = pipeline.predictor.shared_encoder
        with torch.autocast(device_type=pipeline.device.type, enabled=False):
            self._predictor_psf = _prepare(
                encoder,
                self._condition,
                size,
                torch.float32,
                encoder.kernel_attention,
            )
        with torch.autocast(
            device_type=pipeline.device.type,
            dtype=pipeline.amp or torch.bfloat16,
            enabled=pipeline.amp is not None,
        ):
            self._deblur_psf = _prepare(
                pipeline.deblur,
                self._condition,
                size,
                pipeline.amp or torch.float32,
                [
                    block.kernel_attention
                    for block in pipeline.deblur.encoders[:3]
                ],
            )

    def _check(self):
        if _signature(self.pipeline) != self._signature:
            raise RuntimeError("Model changed; create a new FixedPSFInference")

    @property
    def cache_bytes(self):
        return (
            sum(
                tensor.numel() * tensor.element_size()
                for stages in (self._predictor_psf, self._deblur_psf)
                for pair in stages
                for tensor in pair
            )
            + self._condition.numel() * self._condition.element_size()
        )

    @torch.inference_mode()
    def predict_pattern(self, preview):
        self._check()
        if preview.shape != (1, 1, *self.pipeline.layout.image_size):
            raise ValueError("Expected one full-frame grayscale preview")
        if (
            preview.dtype != torch.float32
            or preview.device != self._condition.device
        ):
            raise ValueError("Preview must be FP32 on the pipeline device")
        with torch.autocast(
            device_type=self.pipeline.device.type, enabled=False
        ):
            return self.pipeline.predict_pattern(
                preview, self._condition, prepared_psf=self._predictor_psf
            )

    @torch.inference_mode()
    def restore(self, full, captures=None, masks=None):
        """Restore real/precomputed Full + N YCbCr observations and actual masks."""
        self._check()
        if full.shape != (1, 3, *self.pipeline.layout.image_size):
            raise ValueError("Expected one full-frame YCbCr Full capture")
        if full.dtype != torch.float32 or full.device != self._condition.device:
            raise ValueError("Full must be FP32 on the pipeline device")
        return self.pipeline.restore_full_frame(
            full,
            self._condition,
            captures=captures,
            masks=masks,
            prepared_psf=self._deblur_psf,
        )

    @torch.inference_mode()
    def simulate_reconstruction(self, context, prediction):
        """Separate simulation convenience; context includes a 12-pixel halo."""
        self._check()
        pair = capture.crop_pair(
            prediction.mask, self.pipeline.zero, context.shape[-2:], psf.RADIUS
        )
        captures, _, _ = self.pipeline.capture(
            context, self.pipeline.zero, self._ids, pair
        )
        full = self.pipeline.capture_full(
            context, self.pipeline.zero, self._ids
        )
        n = self.pipeline.capture_count
        masks = pair[
            :, :n, :, psf.RADIUS : -psf.RADIUS, psf.RADIUS : -psf.RADIUS
        ]
        return self.restore(full, captures[:, :n], masks)
