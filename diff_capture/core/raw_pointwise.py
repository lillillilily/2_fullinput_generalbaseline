"""Fixed-coordinate, directly measured Bayer response for each lit panel site.

Each 13x13 patch remains at its original RAW integer indices. There is no
kernel recentring, resampling, spatial pooling, denoising or positivity clamp.
Calibration fluctuations are retained. Positions and camera geometry cannot
be changed. No empirical CFA/loading gain or additional random noise is applied.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .io import sha

SCHEMA = 'native_bayer_pointwise_response_v1'


@dataclass
class PointwiseBank:
    responses: np.ndarray
    anchors: np.ndarray
    geometry: dict


def validate_no_loading(config):
    if config.get('dense_loading'):
        raise ValueError('Legacy dense_loading gain is unsupported; use the model manifest without empirical gain')


def load_pointwise_model(path, manifest):
    validate_no_loading(manifest['config'])
    path = Path(path)
    for name, digest in manifest['files_sha256'].items():
        if sha(path/name) != digest:
            raise ValueError('Changed pointwise model asset: '+name)
    bank = PointwiseBank(np.load(path/'responses.npy', mmap_mode='r'),
                        np.load(path/'anchors.npy', mmap_mode='r'),
                        json.loads((path/'geometry.json').read_text()))
    cfg = manifest['config']
    shape = tuple(cfg['logical_shape_hw'])
    size = 2*cfg['radius']+1
    if bank.responses.shape != (*shape, size, size) or bank.anchors.shape != (*shape, 2):
        raise ValueError('Pointwise bank shape mismatch')
    return bank, manifest, np.load(path/'background.npy', mmap_mode='r')

