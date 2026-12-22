"""Small numerical operators shared by the released projection path.

This module contains only deterministic area reduction, detail diagnostics and
the cubic inverse used by :mod:`worldstrat_realigned.projection`.  Benchmark-only
scoring and candidate methods live in the ignored local experiment archive.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


def area(hr, shape):
    """Area-average CHW high-resolution data onto ``(height, width)``."""
    return np.stack(
        [cv2.resize(b, shape[::-1], interpolation=cv2.INTER_AREA) for b in hr]
    )


def detail(image, valid):
    """Sample horizontal and vertical single-pixel differences every fourth pixel."""
    ok = valid[:-1:4, :-1:4] & valid[1::4, :-1:4] & valid[:-1:4, 1::4]
    center = image[:, :-1:4, :-1:4]
    return np.concatenate(
        [
            (image[:, 1::4, :-1:4] - center)[:, ok],
            (image[:, :-1:4, 1::4] - center)[:, ok],
        ],
        axis=1,
    )


def compare_detail(base, candidate):
    """Compare fine-detail direction and amplitude between two samples."""
    norm0 = np.sqrt((base**2).sum(axis=1, dtype=float))
    norm1 = np.sqrt((candidate**2).sum(axis=1, dtype=float))
    ok = (norm0 > 1e-10) & (norm1 > 1e-10)
    if not ok.any():
        return dict(detail_cosine=None, detail_ratio=None)
    return dict(
        detail_cosine=float(
            np.mean(
                (base * candidate).sum(axis=1, dtype=float)[ok] / (norm0 * norm1)[ok]
            )
        ),
        detail_ratio=float(np.median(norm1[ok] / norm0[ok])),
    )


@lru_cache(maxsize=32)
def _overlap_axis(hr_size: int, lr_size: int) -> np.ndarray:
    """Normalized 1-D area-average matrix for fractional pixel grids."""
    if hr_size < 1 or lr_size < 1:
        raise ValueError("grid dimensions must be positive")
    hr_edges = np.arange(hr_size + 1, dtype=np.float64) * lr_size / hr_size
    lr_edges = np.arange(lr_size + 1, dtype=np.float64)
    out = np.zeros((lr_size, hr_size), dtype=np.float32)
    for i in range(lr_size):
        overlap = np.minimum(hr_edges[1:], lr_edges[i + 1]) - np.maximum(
            hr_edges[:-1], lr_edges[i]
        )
        out[i] = np.maximum(overlap, 0).astype(np.float32)
    return out


@lru_cache(maxsize=32)
def _cubic_inverse_axis(hr_size, lr_size):
    """Invert the LR-to-cubic-to-area round trip along one image axis."""
    if hr_size < lr_size or lr_size < 2:
        raise ValueError("Invalid spatial scale")
    cubic = cv2.resize(
        np.eye(lr_size, dtype=np.float32),
        (hr_size, lr_size),
        interpolation=cv2.INTER_CUBIC,
    ).T
    response = _overlap_axis(hr_size, lr_size) @ cubic
    if np.linalg.cond(response) > 100:
        raise ValueError("Ill-conditioned cubic reconstruction")
    return np.linalg.inv(response)


def _upsample(correction: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return np.stack(
        [cv2.resize(x, (w, h), interpolation=cv2.INTER_CUBIC) for x in correction]
    )


def cubic_residual(residual, shape):
    """Find a smooth HR update whose area averages reproduce LR residuals."""
    iy = _cubic_inverse_axis(shape[0], residual.shape[1])
    ix = _cubic_inverse_axis(shape[1], residual.shape[2])
    return _upsample(iy @ residual @ ix.T, shape)
