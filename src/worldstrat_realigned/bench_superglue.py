"""Optional SuperPoint/SuperGlue registration benchmark.

This module is deliberately outside the production pipeline.  It downloads no
weights unless :func:`match` is called with ``WORLDSTRAT_SUPERGLUE_MODEL`` or
the default public Hugging Face checkpoint.  The model is cached by the
Transformers library and never copied into this repository.

The public checkpoint is the Magic Leap Community ``superglue_outdoor`` model
used by the Transformers SuperGlue integration.  It is useful as an
independent benchmark, while the production registration remains deterministic
and does not require this optional dependency.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import cv2
import numpy as np

DEFAULT_MODEL = "magic-leap-community/superglue_outdoor"
MODEL_REVISION = "f4041f88aa6789c46558efaafc98316c6b58a382"
_LOCK = threading.Lock()
_STATE: tuple[Any, ...] | None = None


def _gray(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Convert a CHW reflectance image into an 8-bit, contrast-normalised PIL input."""
    x = np.asarray(image, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] < 1:
        raise ValueError(f"image must have CHW shape, got {x.shape}")
    y = np.nanmean(x[: min(4, x.shape[0])], axis=0)
    finite = np.isfinite(y) & np.asarray(valid, dtype=bool)
    if not finite.any():
        raise ValueError("valid image has no finite pixels")
    lo, hi = np.percentile(y[finite], [2, 98])
    if not np.isfinite(lo) or hi <= lo:
        lo, hi = float(np.nanmin(y[finite])), float(np.nanmax(y[finite]))
    scale = max(float(hi - lo), 1e-6)
    out = np.clip((np.nan_to_num(y, nan=lo) - lo) / scale, 0, 1)
    return np.ascontiguousarray(np.rint(out * 255).astype(np.uint8))


def _load(model_name: str):
    global _STATE
    with _LOCK:
        if _STATE is not None and _STATE[0] == model_name:
            return _STATE[1:]
        try:
            import torch
            from transformers import AutoImageProcessor, SuperGlueForKeypointMatching
        except ImportError as exc:
            raise RuntimeError(
                "SuperGlue benchmarking needs optional dependencies. Install "
                "requirements-superglue.txt in a separate environment."
            ) from exc
        revision = MODEL_REVISION if model_name == DEFAULT_MODEL else None
        processor = AutoImageProcessor.from_pretrained(
            model_name, revision=revision, use_fast=False
        )
        # Transformers 4.57 exposes SuperGlue through its task-specific class,
        # while AutoModel registration is absent in some minor releases.
        model = SuperGlueForKeypointMatching.from_pretrained(
            model_name, revision=revision
        ).eval()
        device = torch.device("cpu")
        model.to(device)
        _STATE = (model_name, processor, model, device)
        return processor, model, device


def _outputs(processor, model, device, left: np.ndarray, right: np.ndarray):
    from PIL import Image

    # The checkpoint's processor accepts RGB PIL images. Replicate the
    # contrast-normalised grayscale plane so no spectral channel is preferred.
    images = [
        Image.fromarray(np.repeat(image[..., None], 3, axis=2))
        for image in (left, right)
    ]
    inputs = processor(images, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    import torch

    with torch.inference_mode():
        return model(**inputs)


def _matches(outputs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalise Transformers output shapes into matched xy coordinates."""
    points = outputs.keypoints[0].detach().cpu().numpy()
    matches = outputs.matches[0, 0].detach().cpu().numpy()
    scores = outputs.matching_scores[0, 0].detach().cpu().numpy()
    mask = outputs.mask[0].detach().cpu().numpy().astype(bool)
    # A match is an index into the second set of detections, not a row
    # correspondence. Never treat the unmatched (-1) sentinel as an index.
    i = np.flatnonzero(mask[0] & (matches >= 0) & (matches < len(points[1])))
    j = matches[i].astype(np.int64)
    keep = (
        mask[1, j] & np.isfinite(points[0, i]).all(1) & np.isfinite(points[1, j]).all(1)
    )
    return points[0, i[keep]], points[1, j[keep]], scores[i[keep]]


def match(
    proxy: np.ndarray,
    lr_rgbn: np.ndarray,
    valid: np.ndarray,
    *,
    model_name: str | None = None,
    confidence: float = 0.2,
    min_matches: int = 6,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Estimate a proxy-to-LR affine with optional SuperGlue.

    ``proxy`` and ``lr_rgbn`` are CHW arrays on the same LR-sized grid. The
    returned 2x3 matrix maps proxy pixel coordinates to LR pixel coordinates.
    A failed or underconstrained match returns ``None`` and a JSON-safe reason.
    """
    proxy = np.asarray(proxy)
    lr_rgbn = np.asarray(lr_rgbn)
    valid = np.asarray(valid, dtype=bool)
    if proxy.ndim != 3 or lr_rgbn.ndim != 3 or proxy.shape[1:] != lr_rgbn.shape[1:]:
        raise ValueError(
            "proxy and lr_rgbn must be CHW arrays with equal spatial shape"
        )
    if valid.shape != proxy.shape[1:]:
        raise ValueError("valid mask has the wrong shape")
    model_name = model_name or os.environ.get(
        "WORLDSTRAT_SUPERGLUE_MODEL", DEFAULT_MODEL
    )
    try:
        processor, model, device = _load(model_name)
        left, right = _gray(proxy, valid), _gray(lr_rgbn, valid)
        outputs = _outputs(processor, model, device, left, right)
        points0, points1, scores = _matches(outputs)
        # SuperPoint coordinates are divided by the network width and height.
        # Undo its resize in pixel-centre coordinates without integer rounding.
        scale = np.asarray([left.shape[1], left.shape[0]], dtype=np.float32)
        size = np.array(
            [processor.size["width"], processor.size["height"]], dtype=np.float32
        )
        offset = 0.5 * (scale / size - 1)
        points0, points1 = points0 * scale + offset, points1 * scale + offset
    except Exception as exc:
        return None, {
            "method": "superglue",
            "status": "unavailable",
            "reason": str(exc),
            "matches": 0,
            "inliers": 0,
        }
    keep = scores >= float(confidence)
    for points in (points0, points1):
        x, y = np.rint(points).astype(int).T
        keep &= (x >= 0) & (x < valid.shape[1]) & (y >= 0) & (y < valid.shape[0])
        keep &= valid[y.clip(0, valid.shape[0] - 1), x.clip(0, valid.shape[1] - 1)]
    points0, points1, scores = points0[keep], points1[keep], scores[keep]
    diagnostics: dict[str, Any] = {
        "method": "superglue",
        "status": "ok",
        "reason": "",
        "matches": int(len(points0)),
        "confidence_median": float(np.median(scores)) if len(scores) else None,
        "inliers": 0,
    }
    if len(points0) < min_matches:
        diagnostics["status"], diagnostics["reason"] = "failed", "too_few_matches"
        return None, diagnostics
    matrix, mask = cv2.estimateAffinePartial2D(
        points0.astype(np.float32),
        points1.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=1.5,
        maxIters=3000,
        confidence=0.995,
    )
    if matrix is None or mask is None:
        diagnostics["status"], diagnostics["reason"] = "failed", "ransac_failed"
        return None, diagnostics
    if (
        np.linalg.norm(matrix[:, 2]) > 15
        or np.max(np.abs(matrix[:, :2] - np.eye(2))) > 0.08
    ):
        diagnostics.update(status="failed", reason="out_of_bounds")
        return None, diagnostics
    mask = mask.astype(bool)
    diagnostics["inliers"] = int(mask.ravel().sum())
    diagnostics["inlier_fraction"] = float(mask.mean())
    if diagnostics["inliers"] < min_matches:
        diagnostics["status"], diagnostics["reason"] = "failed", "too_few_inliers"
        return None, diagnostics
    diagnostics["residual_median"] = float(
        np.median(
            np.linalg.norm(
                points1[mask.ravel()]
                - cv2.transform(points0[mask.ravel(), None, :], matrix)[:, 0],
                axis=1,
            )
        )
    )
    return matrix.astype(float), diagnostics


__all__ = ["DEFAULT_MODEL", "match"]
