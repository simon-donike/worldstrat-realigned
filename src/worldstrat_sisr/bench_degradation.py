"""Candidate SPOT-to-Sentinel-2 measurement operators for alignment studies.

This module keeps the observed LR image untouched. It produces synthetic LR
diagnostics from an HR candidate so optical assumptions can be benchmarked.
"""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def _validate(
    hr: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, tuple[int, int]]:
    image = np.asarray(hr, dtype=np.float32)
    if image.ndim != 3 or image.shape[0] != 4 or min(image.shape[1:]) < 2:
        raise ValueError("hr must have shape (4, height, width)")
    out_shape = tuple(int(x) for x in shape)
    if (
        len(out_shape) != 2
        or min(out_shape) < 2
        or out_shape[0] > image.shape[1]
        or out_shape[1] > image.shape[2]
    ):
        raise ValueError(f"shape {shape} must be a smaller two-dimensional LR grid")
    if not np.isfinite(image).all():
        raise ValueError("hr must contain only finite values")
    return image, out_shape


def _resize(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return np.stack(
        [cv2.resize(b, (w, h), interpolation=cv2.INTER_AREA) for b in image]
    ).astype("float32")


def _sigmas(value: float | Iterable[float]) -> tuple[float, ...]:
    if isinstance(value, (int, float)):
        return (float(value),) * 4
    result = tuple(float(x) for x in value)
    if len(result) != 4:
        raise ValueError("blur_sigma must contain one value per RGBN band")
    return result


def mtf_degrade(
    hr: np.ndarray, shape: tuple[int, int], *, blur_sigma: float | Iterable[float] = 0.5
) -> np.ndarray:
    """Apply a Gaussian MTF approximation in HR pixels, then area-reduce."""
    image, out_shape = _validate(hr, shape)
    sigmas = _sigmas(blur_sigma)
    blurred = np.stack(
        [
            cv2.GaussianBlur(b, (0, 0), sigma) if sigma > 0 else b
            for b, sigma in zip(image, sigmas)
        ]
    )
    return _resize(blurred, out_shape)


def _opensr_degrade(hr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Use ESAOpenSR/opensr-degradation's NAIPd blur at its documented 4x scale.

    WorldStrat has a non-integer ratio. We therefore first area-resample the
    SPOT target to a 4x LR working grid, apply the package's per-band optical
    blur and bilinear reduction, then return that exact LR grid. This is a
    benchmark operator, not a claim that SPOT has NAIP's response function.
    """
    try:
        import torch
        import opensr_degradation
    except ImportError as exc:
        raise RuntimeError(
            "method='opensr' requires optional opensr-degradation==1.0.1"
        ) from exc
    work = _resize(hr, (shape[0] * 4, shape[1] * 4))
    try:
        pipe = opensr_degradation.pipe("naip_d", add_noise=False)
        with torch.inference_mode():
            # Call only the deterministic optical stage. This avoids learned
            # NAIP harmonization models and any noise injection.
            result = pipe.blur(torch.from_numpy(work))
    except Exception as exc:
        raise RuntimeError(f"opensr-degradation failed: {exc}") from exc
    values = np.asarray(result.detach().cpu(), dtype="float32")
    if values.shape != (4, *shape) or not np.isfinite(values).all():
        raise ValueError(f"Invalid OpenSR result, expected finite RGBN on {shape}")
    return values


def degrade(
    hr: np.ndarray,
    shape: tuple[int, int],
    method: str = "area",
    *,
    blur_sigma: float | Iterable[float] = 0.5,
) -> np.ndarray:
    """Return a synthetic four-band LR observation.

    ``area`` uses pixel-area integration, ``mtf`` applies Gaussian MTF then
    area integration, and ``opensr`` uses the OpenSR NAIPd optical stage.
    Optional methods fail loudly when dependencies or geometry are unavailable.
    """
    image, out_shape = _validate(hr, shape)
    method = str(method).lower()
    if method == "area":
        return _resize(image, out_shape)
    if method == "mtf":
        return mtf_degrade(image, out_shape, blur_sigma=blur_sigma)
    if method in {"opensr", "opensr-degradation", "opensr_degradation"}:
        return _opensr_degrade(image, out_shape)
    raise ValueError(f"unknown degradation method {method!r}")


__all__ = ["degrade", "mtf_degrade"]
