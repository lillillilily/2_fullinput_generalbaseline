"""Differentiable spatial blur, shared by CPU generation and GPU OTF."""

import collections
import functools

import torch
import torch.nn.functional as F
from torch import nn

from diff_capture import geometry as coordinates
from diff_capture import psf


@functools.lru_cache(maxsize=256)
@torch.inference_mode(False)
@torch.no_grad()
def _regions(oy, ox, out_h, out_w, geometry=coordinates.FHD):
    # Geometry depends only on integer crop coordinates, not on PSF or image.
    gy = coordinates.node_axis(out_h, oy, 0, geometry)
    gx = coordinates.node_axis(out_w, ox, 1, geometry)
    cy = gy.floor().long().clamp(max=geometry.grid_size[0] - 2)
    cx = gx.floor().long().clamp(max=geometry.grid_size[1] - 2)
    fy, fx = gy - cy, gx - cx
    regions = []
    for row in torch.unique_consecutive(cy).tolist():
        ys = torch.where(cy == row)[0]
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        wy = fy[y0:y1, None]
        for col in torch.unique_consecutive(cx).tolist():
            xs = torch.where(cx == col)[0]
            x0, x1 = int(xs[0]), int(xs[-1]) + 1
            wx = fx[None, x0:x1]
            blend = torch.stack(
                ((1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx)
            )
            regions.append((row, col, y0, y1, x0, x1, blend))
    return regions


@functools.lru_cache(maxsize=256)
@torch.inference_mode(False)
@torch.no_grad()
def _optical_plan(coords, out_h, out_w, geometry=coordinates.FHD):
    """CPU geometry shared across PSFs; preserve convolution and accumulation order."""
    groups = {}
    for i, (oy, ox) in enumerate(coords):
        for row, col, y0, y1, x0, x1, blend in _regions(
            oy, ox, out_h, out_w, geometry
        ):
            groups.setdefault((y1 - y0, x1 - x0), []).append(
                (i, row, col, y0, y1, x0, x1, blend)
            )
    chunks = []
    for (h, w), entries in groups.items():
        for start in range(0, len(entries), 16):
            chunk = entries[start : start + 16]
            batches, corners, blends, slices = [], [], [], []
            for i, row, col, y0, y1, x0, x1, blend in chunk:
                batches.append(i)
                corners.append(
                    [
                        row * geometry.grid_size[1] + col,
                        row * geometry.grid_size[1] + col + 1,
                        (row + 1) * geometry.grid_size[1] + col,
                        (row + 1) * geometry.grid_size[1] + col + 1,
                    ]
                )
                blends.append(blend)
                slices.append((i, y0, y1, x0, x1))
            chunks.append(
                (
                    h,
                    w,
                    slices,
                    torch.tensor(batches),
                    torch.tensor(corners),
                    torch.stack(blends),
                )
            )
    return chunks


class SpatialBlur(nn.Module):
    def __init__(self, bank: psf.PSFBank):
        super().__init__()
        self.geometry = bank.geometry
        self.psf_numbers = bank.numbers
        self.lab_diagnostics = bank.diagnostics
        self.register_buffer("local_psf_grids", bank.kernels)
        self.register_buffer("psf_maps", bank.conditions)
        self.compact_nodes = bank.conditions.shape[1] == psf.KERNEL_SIZE**2
        if self.compact_nodes:
            active = bank.kernels.ne(0).any(dim=(0,1,2)).nonzero().tolist()
            self.active_offsets = tuple((y-psf.RADIUS,x-psf.RADIUS) for y,x in active)

    @property
    def num_psfs(self):
        return len(self.psf_numbers)

    def condition(self, psf_ids):
        """Return the complete packed sheet; image crops never slice storage cells."""
        return self.psf_maps.index_select(0, psf_ids)

    def forward(self, context, origins, psf_ids, origins_cpu=None):
        coordinates.validate_window(
            (
                context.shape[-2] - 2 * psf.RADIUS,
                context.shape[-1] - 2 * psf.RADIUS,
            ),
            origins,
            len(context),
            self.geometry.image_size,
        )
        # Keep optical computations FP32 even when called inside AMP.
        with torch.autocast(device_type=context.device.type, enabled=False):
            if self.compact_nodes:
                return self._node_forward(context.float(), origins, psf_ids)
            return self._grouped_forward(
                (
                    context.float()
                    if context.dtype in (torch.float16, torch.bfloat16)
                    else context
                ),
                origins if origins_cpu is None else origins_cpu,
                psf_ids,
            )

    def _node_forward(self, context, origins, psf_ids):
        """Bilinearly interpolate each kernel offset for dense measured nodes.

        A fixed offset is sampled from four neighboring centers. This is the
        same output-position convention as grouped convolution, but skips zero
        offsets instead of launching thousands of tiny 25x25 convolutions.
        """
        h,w = context.shape[-2]-24,context.shape[-1]-24
        outputs=[]
        for i,(oy,ox) in enumerate(origins.detach().cpu().tolist()):
            gy=coordinates.node_axis(h,oy,0,self.geometry,context.device)
            gx=coordinates.node_axis(w,ox,1,self.geometry,context.device)
            iy=gy.floor().long().clamp(max=self.geometry.grid_size[0]-2)
            ix=gx.floor().long().clamp(max=self.geometry.grid_size[1]-2)
            fy,fx=gy-iy,gx-ix
            weights=((1-fy[:,None])*(1-fx[None,:]),(1-fy[:,None])*fx[None,:],
                     fy[:,None]*(1-fx[None,:]),fy[:,None]*fx[None,:])
            kernels=self.local_psf_grids[psf_ids[i]]
            result=context.new_zeros((context.shape[1],h,w))
            for dy,dx in self.active_offsets:
                grid=kernels[...,dy+12,dx+12]
                field=sum(grid[(iy+ry)[:,None],(ix+rx)[None,:]]*weight
                          for (ry,rx),weight in zip(((0,0),(0,1),(1,0),(1,1)),weights))
                result=result+context[i,:,12-dy:12-dy+h,12-dx:12-dx+w]*field
            outputs.append(result)
        return torch.stack(outputs)

    def clear_plan_cache(self):
        self._device_plans = collections.OrderedDict()
        self._plan_bytes = 0
        self._flipped_kernels = None
        self._kernel_stamp = None

    def _apply(self, fn, recurse=True):
        self.clear_plan_cache()
        return super()._apply(fn, recurse=recurse)

    @torch.inference_mode(False)
    @torch.no_grad()
    def _plan(self, origins, out_h, out_w, device):
        coords = tuple(tuple(xy) for xy in origins.detach().cpu().tolist())
        key = (coords, out_h, out_w, device)
        if not hasattr(self, "_device_plans"):
            self.clear_plan_cache()
        if key in self._device_plans:
            self._device_plans.move_to_end(key)
            return self._device_plans[key][0]
        chunks = []
        size = 0
        for h, w, entries, batches, corners, blend in _optical_plan(
            coords, out_h, out_w, self.geometry
        ):
            tensors = tuple(t.to(device) for t in (batches, corners, blend))
            size += sum(t.numel() * t.element_size() for t in tensors)
            chunks.append((h, w, entries, *tensors))
        # Only fixed geometry is cached. No image, mask, or autograd graph is retained.
        budget = 128 * 1024**2
        while self._device_plans and self._plan_bytes + size > budget:
            _, (_, old_size) = self._device_plans.popitem(last=False)
            self._plan_bytes -= old_size
        if size <= budget:
            self._device_plans[key] = (chunks, size)
            self._plan_bytes += size
        return chunks

    def _grouped_forward(self, context, origins, psf_ids):
        b, ch, ctx_h, ctx_w = context.shape
        out_h, out_w = ctx_h - 2 * psf.RADIUS, ctx_w - 2 * psf.RADIUS
        chunks = self._plan(origins, out_h, out_w, context.device)
        stamp = (id(self.local_psf_grids), self.local_psf_grids._version)
        if self._kernel_stamp != stamp:
            # Cached constants must remain usable by backward after evaluation.
            with torch.inference_mode(False), torch.no_grad():
                self._flipped_kernels = self.local_psf_grids.flip(
                    (-2, -1)
                ).flatten(0, 2)
            self._kernel_stamp = stamp
        result = context.new_empty((b, ch, out_h, out_w))
        grid_cells = self.geometry.grid_size[0] * self.geometry.grid_size[1]
        for h, w, entries, batches, corners, blend in chunks:
            n = len(entries)
            rois = [
                context[
                    i, :, y0 : y1 + 2 * psf.RADIUS, x0 : x1 + 2 * psf.RADIUS
                ]
                for i, y0, y1, x0, x1 in entries
            ]
            inputs = torch.stack(rois).reshape(
                1, n * ch, h + 2 * psf.RADIUS, w + 2 * psf.RADIUS
            )
            indices = (
                psf_ids.index_select(0, batches)[:, None] * grid_cells + corners
            ).flatten()
            weights = self._flipped_kernels.index_select(0, indices).to(
                context.dtype
            )
            weights = weights.reshape(n, 4, psf.KERNEL_SIZE, psf.KERNEL_SIZE)[
                :, None
            ].expand(-1, ch, -1, -1, -1)
            responses = F.conv2d(
                inputs,
                weights.reshape(
                    n * ch * 4, 1, psf.KERNEL_SIZE, psf.KERNEL_SIZE
                ),
                groups=n * ch,
            ).reshape(n, ch, 4, h, w)
            values = (responses * blend[:, None]).sum(dim=2)
            for j, (i, y0, y1, x0, x1) in enumerate(entries):
                result[i, :, y0:y1, x0:x1] = values[j]
        return result
