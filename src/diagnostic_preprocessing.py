"""Approved, fixed diagnostic arms; not production preprocessing or calibration."""
from __future__ import annotations

import numpy as np

VERSION = 'crop-photometric-ablation-v1'
CONFIG = {'version': VERSION, 'percentiles': [5, 95], 'quantile_method': 'linear',
          'contrast_floor': 64, 'rounding': 'floor(clipped_value+0.5)',
          'scope': 'per-cell, all pixels; labels never used', 'output': 'uint8 grayscale'}


def transform(crops: np.ndarray, arm: str) -> np.ndarray:
    """Preserve shape, geometry and polarity; never mutate the source array."""
    x = np.asarray(crops)
    if x.dtype != np.uint8 or x.ndim not in (2, 3) or x.shape[-2:] != (42, 42):
        raise ValueError('expected uint8 (...,42,42) crops')
    if arm not in ('A', 'B', 'C'):
        raise ValueError('arm must be A, B or C')
    if arm == 'A':
        return x.copy()
    z = x.astype(np.float64)
    lo, hi = np.quantile(z, [.05, .95], axis=(-2, -1), keepdims=True, method='linear')
    if arm == 'B':
        z = z + 255 - hi
    else:
        z = 255 + (z - hi) * (255 / np.maximum(hi - lo, 64))
    return np.floor(np.clip(z, 0, 255) + .5).astype(np.uint8)


def describe(crops: np.ndarray) -> dict:
    z = np.asarray(crops).reshape(-1, 42 * 42).astype(np.float32)
    if not len(z):
        return {'count': 0}
    med = np.median(z, axis=1)
    contrast = np.quantile(z, .95, axis=1) - np.quantile(z, .05, axis=1)
    return {'count': len(z), 'min': int(z.min()), 'max': int(z.max()),
            'crop_median_p05_p50_p95': np.quantile(med, [.05, .5, .95]).tolist(),
            'crop_std_p05_p50_p95': np.quantile(z.std(axis=1), [.05, .5, .95]).tolist(),
            'crop_p95_minus_p05_median': float(np.median(contrast))}
