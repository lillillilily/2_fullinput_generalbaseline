"""Learned binary pattern with a sigmoid straight-through gradient."""

import torch


def binary_mask(logits, temperature=1.0, exact_half=False):
    """
    Hard forward / sigmoid STE backward.

    For exact-half masks, center the surrogate on the ranking threshold
    and bound its RMS. Global offsets and large score magnitudes must not
    saturate the backward pass while leaving the hard ranking unchanged.

    exact_half=True:
        각 sample마다 정확히 절반의 pixel만 1이 되도록 한다.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    if logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("Expected logits [B,1,H,W]")

    if exact_half:
        flat = logits.flatten(1)
        ids = torch.argsort(flat, dim=1, descending=True, stable=True)
        hard = torch.zeros_like(flat)
        hard.scatter_(1, ids[:, : flat.shape[1] // 2], 1)
        hard = hard.reshape_as(logits)

        # Midpoint between the last selected and first unselected score.
        # Keep centering/scaling in the graph: common offsets have no
        # effect on ranking and should receive no surrogate gradient.
        ranked = flat.gather(1, ids)
        half = flat.shape[1] // 2
        threshold = ranked[:, half - 1 : half + 1].mean(dim=1, keepdim=True)
        centered = flat - threshold
        scale = (
            centered.square().mean(dim=1, keepdim=True).clamp_min(1.0).sqrt()
        )
        surrogate = (centered / scale).reshape_as(logits)

    else:
        hard = (logits > 0).to(logits.dtype)
        surrogate = logits

    soft = torch.sigmoid(surrogate / temperature)

    # forward: hard
    # backward: soft sigmoid gradient
    mask = soft + (hard - soft).detach()

    return mask, soft
