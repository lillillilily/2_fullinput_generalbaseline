"""Median-centered 8-bit previews and optional unscaled sensor-DN TIFFs."""
from pathlib import Path
import numpy as np
import tifffile
from PIL import Image

IMAGE_LABELS = ("restored", "gt", "full", "masked_blur", "masked_blur_complement")
DEFAULT_EXPORT = dict(png=True, preview_tiff=False, tiff=False, tiff_files=["d5_restored"],
                      png_percentiles=None, png_range_dn=None)


def export_pair(directory, name, prediction, target, settings, *, captures=None):
    directory = Path(directory)
    prediction, target = np.asarray(prediction), np.asarray(target)
    if prediction.ndim != 2 or prediction.shape != target.shape:
        raise ValueError("Export requires matching 2D sensor-G images")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("Cannot export nonfinite sensor DN")
    record = dict(domain="sensor_green_dn", shape_hw=list(target.shape))
    images = dict(restored=prediction, gt=target)
    if captures is not None and (settings["tiff"] or settings["png"]):
        images["full"], images["masked_blur"], images["masked_blur_complement"] = captures
        for label, array in images.items():
            if array.shape != target.shape or not np.isfinite(array).all():
                raise ValueError(f"Invalid sensor image for {label}")
    if settings["tiff"]:
        files = {}
        selection = settings.get("tiff_files", "all")
        for label, array in images.items():
            if selection != "all" and f"{name}_{label}" not in selection:
                continue
            path = directory/f"{name}_{label}.tiff"
            tifffile.imwrite(path, np.asarray(array,dtype=np.float32), photometric="minisblack")
            files[label] = path.name
        if files:
            record["float_tiff"] = dict(files=files, dtype="float32", normalization=False, clipping=False)
    if settings["png"]:
        fixed = settings["png_range_dn"]
        percentiles = settings["png_percentiles"]
        shared = fixed
        if shared is None and percentiles is not None:
            shared = np.percentile(target, percentiles).tolist()
        constant_fallback = bool(shared is not None and shared[1] <= shared[0])
        if constant_fallback:
            shared = [min(shared[0], 0.0), max(shared[1], 1.0)]
        files = {}
        for label, array in images.items():
            values = array.astype(np.float64)
            median = float(np.median(values))
            if shared is None:
                delta = values - median
                span = float(np.abs(delta).max())
                lo, hi = median - span, median + span
                image = (np.rint(127.5 * (1 + delta / span)).astype(np.uint8)
                         if span else np.full(array.shape, 128, dtype=np.uint8))
            else:
                lo, hi = shared
                scaled = (values-lo)/(hi-lo)
                image = np.rint(np.clip(scaled, 0, 1)*255).astype(np.uint8)
            path = directory/f"{name}_{label}.png"
            Image.fromarray(image).save(path)
            files[label] = dict(file=path.name, range_dn=[lo, hi], median_dn=median,
                below_range_fraction=float(np.mean(array<lo)),
                above_range_fraction=float(np.mean(array>hi)))
        record["png"] = dict(dtype="uint8", mode="L", range_dn=shared,
            range_source="fixed" if fixed is not None else ("target_percentiles" if shared is not None else "per_image_median"),
            target_percentiles=None if fixed is not None else settings["png_percentiles"],
            constant_target_fallback=constant_fallback, shared_range=shared is not None,
            display_only=True, gamma_applied=False, files=files)
    return record
