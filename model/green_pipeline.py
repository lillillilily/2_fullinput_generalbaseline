"""Single-channel restoration and differentiable Green capture composition."""
import torch
from torch import nn
from data.layout import ImageLayout
from model.coordinates import PSFGeometry
from diff_capture.green import DN_SCALE, SHAPE, GreenSimulator, measured_condition
from model.deblur import FullAnchoredDeblur
from model.predictor import FHDPredictor
from model.archs.mask import binary_mask
from model.archs.training import set_padding


class GreenPipeline(nn.Module):
    # Three stride-2 stages must see the same phase as the padded full frame.
    crop_alignment = 8

    def __init__(self, *, width=64, deep_blocks=28, predictor_width=16, alpha_init=0.1,
                 legacy_v1=False, restoration_norm="sensor", mask_backward="median"):
        super().__init__()
        if restoration_norm not in ("sensor", "full_mean") or (legacy_v1 and restoration_norm != "sensor"):
            raise ValueError("Unsupported restoration normalization for this architecture")
        self.restoration_norm = restoration_norm
        self.mask_backward = mask_backward
        self.layout = ImageLayout(SHAPE, multiple=self.crop_alignment)
        self.geometry = PSFGeometry(image_size=self.layout.canvas_size,
            field_size=SHAPE, offset_yx=self.layout.offset_yx, grid_size=(12,16),
            cell_size=13, method="green_measured")
        self.deblur = FullAnchoredDeblur(width=width, deep_blocks=deep_blocks,
            geometry=self.geometry, alpha_init=alpha_init, image_channels=1,
            filtered_upsampling=not legacy_v1)
        set_padding(self.deblur, "zeros" if legacy_v1 else "replicate")
        self.predictor = FHDPredictor(width=predictor_width, geometry=self.geometry)
        self.register_buffer("condition", measured_condition())
        self.simulator = None
        self._simulator_golden = None

    def enable_simulator(self, golden_pos=None):
        from pathlib import Path
        key = None if golden_pos is None else str(Path(golden_pos).resolve())
        if self.simulator is None or self._simulator_golden != key:
            # Release the previous fixed bank before loading another session map.
            self.simulator = None
            self.simulator = GreenSimulator(golden_pos=golden_pos).to(self.condition.device)
            # Calibration is verified/reloaded, never duplicated in checkpoints.
            for module in self.simulator.modules():
                module._non_persistent_buffers_set.update(module._buffers)
            self._simulator_golden = key
        self.simulator.to(self.condition.device)

    def restoration_scale(self, full_dn):
        """Per-sample scale from the unpadded physical Full, before any crop."""
        if tuple(full_dn.shape[-2:]) != SHAPE:
            raise ValueError("Scale requires the complete physical Full frame")
        if self.restoration_norm == "full_mean":
            return full_dn.mean((-2, -1), keepdim=True).clamp_min(1.)
        return full_dn.new_full((len(full_dn), 1, 1, 1), DN_SCALE)

    def restore(self, full_dn, captures_dn=None, masks=None, *, origin=None, scale=None):
        """Accept/return sensor G DN; explicitly scale only at network boundary."""
        full_frame = tuple(full_dn.shape[-2:]) == SHAPE
        if scale is None:
            if not full_frame and self.restoration_norm == "full_mean":
                raise ValueError("Crops require the full-frame scale")
            scale = self.restoration_scale(full_dn) if full_frame else full_dn.new_full((len(full_dn),1,1,1), DN_SCALE)
        if scale.shape != (len(full_dn),1,1,1):
            raise ValueError("Expected one DN scale per sample")
        if full_frame:
            if origin is not None and tuple(origin) != (0,0):
                raise ValueError("Full frame origin must be zero")
            full_dn = self.layout.pad(full_dn)
            if captures_dn is not None:
                captures_dn, masks = self.layout.pad(captures_dn), self.layout.pad(masks)
            origins = torch.zeros((len(full_dn),2),dtype=torch.long,device=full_dn.device)
        else:
            if origin is None:
                raise ValueError("Crops require physical (y,x) origin")
            origins = torch.tensor([origin],device=full_dn.device,dtype=torch.long).expand(len(full_dn),-1)
            origins = self.layout.network_origins(origins)
            if bool((origins % self.crop_alignment != 0).any()):
                raise ValueError("Crop origin must align to the 8-pixel padded network grid")
        restored = self.deblur(full_dn/scale,
            self.condition.expand(len(full_dn),-1,-1,-1),
            captures=None if captures_dn is None else captures_dn/scale[:,None],
            masks=masks, origins=origins) * scale
        return self.layout.unpad(restored) if full_frame else restored

    def forward(self, panel_codes, *, input_mode, real_full=None, crop=None,
                binary_surrogate=False, golden_pos=None, return_scale=False, return_captures=False):
        """real: measured Full + simulated pair; sim: all observations simulated.

        Panel codes are the actual unmasked display input (not sensor DN).
        Both modes use Full as predictor preview and restoration anchor.
        Ground truth is deliberately not an argument to this inference API.
        return_captures appends the full physical (Full, M, 1-M) images in DN.
        """
        if input_mode not in ("real", "sim"):
            raise ValueError("input_mode must be real or sim")
        if (panel_codes.ndim != 4 or panel_codes.shape[0] < 1
                or tuple(panel_codes.shape[1:]) != (1, *SHAPE)
                or panel_codes.dtype != torch.float32
                or panel_codes.device != self.condition.device
                or not torch.isfinite(panel_codes).all()
                or torch.any((panel_codes < 0) | (panel_codes > 255))):
            raise ValueError("Expected finite float32 full panel codes [B,1,540,960] in 0..255 on model device")
        if input_mode == "real":
            if (real_full is None or real_full.shape != panel_codes.shape
                    or real_full.device != panel_codes.device
                    or real_full.dtype != torch.float32 or not torch.isfinite(real_full).all()):
                raise ValueError("real input requires matching finite float32 real_full in sensor G DN")
        elif real_full is not None:
            raise ValueError("sim input accepts panel codes only; real_full must be absent")
        if binary_surrogate and not torch.all(panel_codes.detach() == 192):
            raise ValueError("Handoff binary surrogate is calibrated for 0/G192 only")
        if crop is not None:
            if len(crop) != 4 or any(type(v) is not int for v in crop):
                raise ValueError("Crop must be integer (y,x,height,width)")
            y,x,h,w = crop
            if min(y,x)<0 or min(h,w)<1 or y+h>SHAPE[0] or x+w>SHAPE[1]:
                raise ValueError("Crop outside output")
            if h % self.crop_alignment or w % self.crop_alignment:
                raise ValueError("Crop dimensions must be multiples of 8")
        self.enable_simulator(golden_pos)
        if input_mode == "real":
            full, valid = real_full, torch.ones_like(real_full, dtype=torch.bool)
        else:
            full, valid = self.simulator(panel_codes)
        logits = self.predictor(self.layout.pad(full.detach()/DN_SCALE),
                                self.condition.expand(len(panel_codes),-1,-1,-1))
        actual, _ = binary_mask(self.layout.unpad(logits), backward=self.mask_backward)
        if binary_surrogate:
            a, _ = self.simulator.binary_g192(actual)
            b, _ = self.simulator.binary_g192(1-actual)
        else:
            a, _ = self.simulator(panel_codes, actual)
            b, _ = self.simulator(panel_codes, 1-actual)
        pair, masks = torch.stack((a,b),1), torch.stack((actual,1-actual),1)
        scale = self.restoration_scale(full)
        extra = (scale,) if return_scale else ()
        if return_captures:
            extra += ((full, a, b),)
        if crop is None:
            return (self.restore(full, pair, masks, scale=scale), actual, valid, *extra)

        # Use the full-frame stride phase even when the requested rectangle
        # touches the two reflected rows above or below the physical frame.
        (sy, sx), (ty, tx) = self.layout.aligned_crop(crop)
        full, pair, masks = (self.layout.pad(v)[..., sy, sx] for v in (full, pair, masks))
        oy, ox = self.layout.offset_yx
        restored = self.restore(full, pair, masks, origin=(sy.start - oy, sx.start - ox), scale=scale)
        return (restored[..., ty, tx], actual, valid[..., y:y+h, x:x+w], *extra)

    def simulate(self, codes, *, crop=None, binary_surrogate=False):
        """Compatibility wrapper for the explicit sim-input mode."""
        return self(codes, input_mode="sim", crop=crop, binary_surrogate=binary_surrogate)
