"""Deterministic SPOT RGB-NIR and panchromatic benchmark fusions.

The cache keeps the native 6 m four-band SPOT product in ``cache/rgbn`` and
the native 1.5 m panchromatic product in ``cache/pan``.  These routines are
deliberately simple benchmark baselines.  They do not use Sentinel-2 values
and they leave the input digital-number scale unchanged.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Final

import cv2
import numpy as np
import rasterio

from .source import HR, cache_path, native_path

METHODS: Final[tuple[str, ...]] = (
    "native_upsampled",
    "highpass_pan",
    "brovey_ratio",
    "native_detail",
    "native_ratio",
)


def _read(path: Path) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            arr = src.read()
    if arr.ndim != 3:
        raise ValueError(f"expected band-first raster at {path}, got {arr.shape}")
    return arr.astype(np.float32, copy=False)


def _resize(array: np.ndarray, shape: tuple[int, int], *, order: int) -> np.ndarray:
    interpolation = cv2.INTER_NEAREST if order == 0 else cv2.INTER_LINEAR
    return cv2.resize(
        array.astype(np.float32, copy=False),
        (shape[1], shape[0]),
        interpolation=interpolation,
    ).astype(np.float32, copy=False)


def _native(rgbn: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.stack([_resize(band, shape, order=1) for band in rgbn], axis=0)


def _valid_mask(
    rgbn: np.ndarray, pan: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    rgb_mask = _resize(np.all(rgbn > 0, axis=0).astype(np.float32), shape, order=0)
    pan_mask = _resize((pan[0] > 0).astype(np.float32), shape, order=0)
    return (rgb_mask > 0.5) & (pan_mask > 0.5)


def _pan_in_rgbn_units(base: np.ndarray, pan: np.ndarray) -> np.ndarray:
    """Scale PAN to the RGB mean using a robust median ratio."""
    intensity = np.mean(base[:3], axis=0)
    valid = (pan[0] > 0) & (intensity > 0)
    if not np.any(valid):
        return pan[0].astype(np.float32)
    ratio = np.median(intensity[valid]) / max(np.median(pan[0][valid]), 1.0)
    return pan[0].astype(np.float32) * float(ratio)


def _highpass(base: np.ndarray, pan: np.ndarray) -> np.ndarray:
    # Native RGBN is 263 px for a 1054 px PAN scene, approximately 4x.  A
    # two-pixel blur on the PAN grid removes broad radiometry and retains PAN
    # detail while keeping the result in the original SPOT DN units.
    p = _pan_in_rgbn_units(base, pan)
    blur = cv2.GaussianBlur(
        p, (0, 0), sigmaX=2.0, sigmaY=2.0, borderType=cv2.BORDER_REPLICATE
    )
    detail = p - blur
    return base + detail[None, ...]


def _brovey(base: np.ndarray, pan: np.ndarray) -> np.ndarray:
    p = _pan_in_rgbn_units(base, pan)
    # The ratio is local, so low-frequency PAN/RGB brightness differences do
    # not become artificial colour gains.  NIR receives the same spatial
    # detail ratio as the visible channels.
    pan_blur = cv2.GaussianBlur(
        p, (0, 0), sigmaX=2.0, sigmaY=2.0, borderType=cv2.BORDER_REPLICATE
    )
    ratio = p / np.maximum(pan_blur, 1e-6)
    return base * ratio[None, ...]


def _detail(rgbn, published, ratio=False):
    """Replace coarse color while retaining the published per-band high-pass."""
    shape = published.shape[1:]
    valid = np.any(published != 0, axis=0)
    coarse = np.stack(
        [
            cv2.resize(b, rgbn.shape[1:][::-1], interpolation=cv2.INTER_AREA)
            for b in published
        ]
    )
    keep = (
        cv2.resize(
            valid.astype("float32"), rgbn.shape[1:][::-1], interpolation=cv2.INTER_AREA
        )
        > 0.999
    ) & np.all(rgbn > 0, axis=0)
    if not keep.any():
        raise ValueError("Missing common SPOT coverage")
    # Native RGBN and the distributed pansharpened product can have very
    # different gains. Tie their per-band medians before adding detail.
    gain = np.median(coarse[:, keep], axis=1) / np.median(rgbn[:, keep], axis=1)
    desired = rgbn * gain[:, None, None]
    if ratio:
        # A bounded gain avoids subtracting a coarse offset from dark detail.
        scales = np.clip(desired / np.maximum(coarse, 1), 0.45, 2.2)
        scales[:, ~keep] = 1
        result = published * _native(scales, shape)
    else:
        delta = desired - coarse
        delta[:, ~keep] = 0
        result = published + _native(delta, shape)
    result[:, ~valid] = 0
    return result


def fuse(root: Path, tile: str, method: str, shape: tuple[int, int]) -> np.ndarray:
    """Fuse native SPOT inputs into a ``(4, H, W)`` float32 benchmark target.

    ``method`` is one of :data:`METHODS`.  ``shape`` is ``(height, width)``
    on the desired HR grid.  Invalid pixels are exactly zero.  The returned
    values retain the uint16 source's original SPOT DN scale.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {METHODS}")
    if len(shape) != 2 or any(int(v) <= 0 for v in shape):
        raise ValueError(f"shape must be a positive (height, width), got {shape}")
    shape = (int(shape[0]), int(shape[1]))
    root = Path(root)
    cache = root / "cache"
    rgbn = _read(native_path(cache, tile, "rgbn"))
    pan = _read(native_path(cache, tile, "pan"))
    if rgbn.shape[0] != 4 or pan.shape[0] != 1:
        raise ValueError(f"expected RGBN/PAN inputs, got {rgbn.shape} and {pan.shape}")
    base = _native(rgbn, shape)
    if method == "native_upsampled":
        output = base
    elif method == "highpass_pan":
        output = _highpass(base, _resize(pan[0], shape, order=1)[None, ...])
    elif method in ("native_detail", "native_ratio"):
        published = _read(cache_path(cache, tile, HR))
        if published.shape != (4, *shape):
            raise ValueError("Expected the published SPOT target dimensions")
        output = _detail(rgbn, published, ratio=method == "native_ratio")
    else:
        output = _brovey(base, _resize(pan[0], shape, order=1)[None, ...])
    mask = _valid_mask(rgbn, pan, shape)
    # SPOT DN is non-negative.  Clipping only removes numerical overshoot from
    # the additive high-pass baseline and does not rescale the product.
    output = np.maximum(output, 0.0)
    output[:, ~mask] = 0.0
    return np.asarray(output, dtype=np.float32)
