"""Measured pointwise Bayer response with a fixed gamma-2.2 LUT coordinate."""
import json
from pathlib import Path

import numpy as np


def radiometry_gamma(radiometry):
    """Validate the retained interpolation coordinate, x=(code/255)^2.2."""
    gamma = float(radiometry.get('input_gamma', float('nan')))
    if radiometry.get('interpolation') != 'linear_gamma_axis' or gamma != 2.2:
        raise ValueError('The retained model requires a gamma-2.2-axis LUT')
    return gamma


def load_raw_model(path):
    path = Path(path)
    manifest = json.loads((path / 'model.json').read_text())
    if manifest.get('schema') != 'native_bayer_pointwise_response_v1':
        raise ValueError('Only the measured pointwise response model is supported')
    radiometry_gamma(manifest['config']['radiometry'])
    from .raw_pointwise import load_pointwise_model
    return load_pointwise_model(path, manifest)
