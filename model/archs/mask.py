"""Learned binary pattern with a sigmoid straight-through gradient."""

import torch


def _soft_half(flat, ranked):
    """Solve sum(sigmoid((x-t)/T)) = N/2 with a per-image frozen bandwidth."""
    with torch.no_grad():
        n = flat.size(1)
        center = ranked[:, n//2-1:n//2+1].mean(1, keepdim=True)
        # Half the interquartile range resists the large frame-edge outliers.
        temperature = ((ranked[:, n//4:n//4+1] - ranked[:, 3*n//4:3*n//4+1]) * .5).clamp_min(1e-7)
        z = (flat-center)/temperature
        lo, hi = torch.full_like(center,-24.), torch.full_like(center,24.)
        for _ in range(26):
            mid = (lo+hi)*.5
            high_mass = torch.sigmoid(z-mid).mean(1,keepdim=True) > .5
            lo, hi = torch.where(high_mass,mid,lo), torch.where(high_mass,hi,mid)
        offset = (lo+hi)*.5
        p = torch.sigmoid(z-offset)
        w = p*(1-p)
        w = w/w.sum(1,keepdim=True).clamp_min(1e-12)
    # Implicit derivative of the mass constraint. No gradient through sort,
    # temperature estimation or bisection, and no privileged median pixels.
    dt = ((flat-flat.detach())*w).sum(1,keepdim=True)
    return torch.sigmoid((flat-center-dt)/temperature-offset)


def binary_mask(logits, *, backward="median"):
    """Global exact-half hard mask with selectable straight-through gradient."""
    flat = logits.flatten(1)
    ids = torch.argsort(flat, dim=1, descending=True, stable=True)
    hard = torch.zeros_like(flat)
    hard.scatter_(1, ids[:, : flat.shape[1] // 2], 1)
    hard = hard.reshape_as(logits)

    ranked = flat.gather(1, ids)
    if backward == "soft_topk":
        if flat.size(1)%2:
            raise ValueError("soft_topk requires even pixel count")
        soft = _soft_half(flat, ranked).reshape_as(logits)
        return hard + (soft-soft.detach()), soft
    if backward != "median":
        raise ValueError("Unknown mask backward rule")
    half = flat.shape[1] // 2
    threshold = ranked[:, half - 1 : half + 1].mean(dim=1, keepdim=True)
    centered = flat - threshold
    scale = centered.square().mean(dim=1, keepdim=True).clamp_min(1.0).sqrt()
    soft = torch.sigmoid((centered / scale).reshape_as(logits))
    return soft + (hard - soft).detach(), soft
