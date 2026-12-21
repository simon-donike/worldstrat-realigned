"""Deterministic radiometric back-projection candidates.

These methods adjust an already registered SPOT target so that its supplied
degradation agrees with the observed Sentinel-2 RGBN bands.  The Sentinel-2
array is never modified.  ``fit_mask`` is deliberately the only low-resolution
support used to estimate a correction, which makes the returned diagnostics
safe to evaluate on an independent mask.

The spatial variants interpolate corrections from LR residuals. Corrections
can change the HR texture, especially at sharp edges, changes in land cover
and mask boundaries. Every method returns a fresh array and diagnostics.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable

import cv2
import numpy as np

METHODS = (
    "identity",
    "additive_global",
    "ratio_global",
    "additive_smooth",
    "ratio_smooth",
    "backprojection",
    "adjoint",
    "cubic_inverse",
    "cubic_half",
)


def _check_inputs(
    hr: np.ndarray,
    lr_rgbn: np.ndarray,
    fit_mask: np.ndarray,
    hr_valid: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h = np.asarray(hr, dtype=np.float32)
    l = np.asarray(lr_rgbn, dtype=np.float32)
    mask = np.asarray(fit_mask, dtype=bool)
    if h.ndim != 3 or l.ndim != 3 or h.shape[0] != l.shape[0]:
        raise ValueError("hr and lr_rgbn must both be CHW with equal channel counts")
    if mask.shape != l.shape[1:]:
        raise ValueError(f"fit_mask has shape {mask.shape}, expected {l.shape[1:]}")
    valid = (
        np.ones(h.shape[1:], dtype=bool)
        if hr_valid is None
        else np.asarray(hr_valid, dtype=bool)
    )
    if valid.shape != h.shape[1:]:
        raise ValueError(f"hr_valid has shape {valid.shape}, expected {h.shape[1:]}")
    finite_hr = np.all(np.isfinite(h), axis=0)
    finite_lr = np.all(np.isfinite(l), axis=0)
    return h, l, mask & finite_lr, valid & finite_hr


def _degrade(
    degrade: Callable[[np.ndarray], np.ndarray],
    image: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    result = np.asarray(degrade(image), dtype=np.float32)
    if result.shape != (image.shape[0], *shape):
        raise ValueError(
            f"degrade returned {result.shape}, expected {(image.shape[0], *shape)}"
        )
    if not np.isfinite(result).all():
        raise ValueError("degrade returned non-finite values")
    return result


def _robust_median(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    if mad > 1e-8:
        keep = np.abs(values - med) <= max(4.5 * 1.4826 * mad, 0.002)
        if keep.any():
            med = float(np.median(values[keep]))
    return med


def _fit_masked(residual: np.ndarray, support: np.ndarray, sigma: float) -> np.ndarray:
    """Interpolate sparse residuals while normalising by available support."""
    out = np.empty_like(residual, dtype=np.float32)
    kernel = (0, 0)
    for band in range(residual.shape[0]):
        values = np.where(support, residual[band], 0.0).astype(np.float32)
        weights = support.astype(np.float32)
        if sigma > 0:
            values = cv2.GaussianBlur(values, kernel, sigma)
            weights = cv2.GaussianBlur(weights, kernel, sigma)
        out[band] = values / np.maximum(weights, 1e-4)
        # A hole beyond the Gaussian support should not receive an arbitrary
        # value.  Use the robust fit median there.
        fallback = _robust_median(residual[band, support]) if support.any() else 0.0
        out[band, weights < 1e-4] = fallback
    return out


def _upsample(correction: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return np.stack(
        [cv2.resize(x, (w, h), interpolation=cv2.INTER_CUBIC) for x in correction]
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
def _adjoint_stencil(
    hr_shape: tuple[int, int], lr_shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cache separable transpose weights and edge normalization."""
    hh, hw = map(int, hr_shape)
    lh, lw = map(int, lr_shape)
    ay, ax = _overlap_axis(hh, lh), _overlap_axis(hw, lw)
    norm = ay.T @ np.ones((lh, lw), dtype=np.float32) @ ax
    return ay, ax, np.maximum(norm, 1e-8)


def _adjoint_residual(residual: np.ndarray, hr_shape: tuple[int, int]) -> np.ndarray:
    """Apply the normalized transpose of separable area downsampling."""
    ay, ax, norm = _adjoint_stencil(hr_shape, residual.shape[1:])
    return np.stack([(ay.T @ band @ ax) / norm for band in residual]).astype(np.float32)


@lru_cache(maxsize=32)
def _cubic_inverse_axis(hr_size, lr_size):
    """Invert the LR-to-cubic-to-area round trip along one image axis."""
    if hr_size < lr_size or lr_size < 2:
        raise ValueError("Invalid spatial scale")
    # Each row of the identity is a 1-D impulse in LR pixel coordinates.
    # Resize along x only. Transpose the result to obtain a synthesis matrix.
    cubic = cv2.resize(
        np.eye(lr_size, dtype=np.float32),
        (hr_size, lr_size),
        interpolation=cv2.INTER_CUBIC,
    ).T
    response = _overlap_axis(hr_size, lr_size) @ cubic
    if np.linalg.cond(response) > 100:
        raise ValueError("Ill-conditioned cubic reconstruction")
    return np.linalg.inv(response)


def _cubic_residual(residual, shape):
    """Find a smooth HR update whose area averages reproduce the LR residual."""
    iy = _cubic_inverse_axis(shape[0], residual.shape[1])
    ix = _cubic_inverse_axis(shape[1], residual.shape[2])
    return _upsample(iy @ residual @ ix.T, shape)


def _stats(
    before: np.ndarray, after: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> dict[str, Any]:
    if not mask.any():
        return {"fit_pixels": 0, "fit_mae_before": None, "fit_mae_after": None}
    a = before[:, mask]
    b = after[:, mask]
    y = target[:, mask]
    return {
        "fit_pixels": int(mask.sum()),
        "fit_mae_before": float(np.mean(np.abs(a - y))),
        "fit_mae_after": float(np.mean(np.abs(b - y))),
        "fit_rmse_before": float(np.sqrt(np.mean((a - y) ** 2))),
        "fit_rmse_after": float(np.sqrt(np.mean((b - y) ** 2))),
    }


def refine(
    hr: np.ndarray,
    lr_rgbn: np.ndarray,
    fit_mask: np.ndarray,
    method: str,
    degrade: Callable[[np.ndarray], np.ndarray],
    *,
    hr_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply one of the radiometric back-projection candidates.

    Parameters are arrays in reflectance units.  ``degrade`` receives a CHW HR
    array and must return the same bands at LR dimensions.  The returned HR
    array never aliases or mutates ``hr``.  Corrections are estimated solely
    from ``fit_mask``.  A benchmark should reserve a separate mask for final
    metrics because the fit metrics in the diagnostics are in-sample.
    """
    if method not in METHODS:
        raise ValueError(
            f"Unknown back-projection method {method!r}; choose from {METHODS}"
        )
    original, target, support, valid = _check_inputs(hr, lr_rgbn, fit_mask, hr_valid)
    out = original.copy()
    diagnostics: dict[str, Any] = {
        "method": method,
        "iterations": 0,
        "fit_only": True,
        "uses_high_frequency": False,
        "reason": None,
    }
    if method == "identity" or not support.any():
        diagnostics["reason"] = "identity" if method == "identity" else "empty_fit_mask"
        pred = _degrade(degrade, out, target.shape[1:])
        diagnostics.update(_stats(pred, pred, target, support))
        return out, diagnostics

    initial = _degrade(degrade, out, target.shape[1:])
    iterations = (
        1
        if method.endswith("global") or method.startswith("cubic_")
        else (5 if method in {"backprojection", "adjoint"} else 2)
    )
    smooth = method in {"additive_smooth", "ratio_smooth", "backprojection"}
    ratio = method.startswith("ratio")
    alpha = 0.65 if method == "backprojection" else (0.8 if smooth else 1.0)
    eps = 1e-4
    for _ in range(iterations):
        pred = _degrade(degrade, out, target.shape[1:])
        if method.startswith("cubic_"):
            # Zero conditions outside the fit support keep their area averages
            # stable. Neither cloud values nor held-out targets enter the solve.
            residual = np.where(support, target - pred, 0)
            correction_hr = _cubic_residual(residual, out.shape[1:])
            weight = 0.5 if method == "cubic_half" else 1.0
            out += weight * np.clip(correction_hr, -0.12, 0.12)
        elif ratio:
            denominator = np.maximum(np.abs(pred), eps)
            observations = target / denominator
            gain = np.ones(pred.shape[0], dtype="float32")
            for band in range(pred.shape[0]):
                gain[band] = _robust_median(observations[band, support])
            correction_lr = np.clip(gain, 0.5, 2.0)
            if smooth:
                # Spatial gain is estimated from fit pixels only.  A residual
                # ratio around one is numerically stable on dark pixels.
                values = np.clip(observations - 1.0, -0.5, 0.5)
                correction_lr = 1.0 + _fit_masked(values, support, 1.25)
                correction_hr = _upsample(correction_lr, out.shape[1:])
                out *= 1.0 + alpha * (correction_hr - 1.0)
            else:
                out *= 1.0 + alpha * (correction_lr[:, None, None] - 1.0)
        elif method == "adjoint":
            residual = target - pred
            residual[:, ~support] = 0.0
            scales = np.maximum(np.median(np.abs(residual[:, support]), axis=1), 0.002)
            residual = np.clip(
                residual,
                -6.0 * scales[:, None, None],
                6.0 * scales[:, None, None],
            )
            correction_hr = _adjoint_residual(residual, out.shape[1:])
            # Damp and bound each HR update. This remains stable if the
            # supplied degrade includes a non-area point-spread function.
            out += np.clip(0.7 * correction_hr, -0.08, 0.08)
        else:
            residual = target - pred
            if smooth:
                # Clip only the estimated LR residual. Texture already in HR
                # is carried through unchanged by the additive update.
                scales = np.maximum(
                    np.median(np.abs(residual[:, support]), axis=1), 0.002
                )
                clipped = np.clip(
                    residual, -6.0 * scales[:, None, None], 6.0 * scales[:, None, None]
                )
                correction_lr = _fit_masked(clipped, support, 1.25)
                correction_hr = _upsample(correction_lr, out.shape[1:])
                out += alpha * correction_hr
            else:
                correction_lr = np.array(
                    [
                        _robust_median(residual[band, support])
                        for band in range(residual.shape[0])
                    ],
                    dtype=np.float32,
                )
                out += alpha * correction_lr[:, None, None]
        out[:, ~valid] = original[:, ~valid]
    final = _degrade(degrade, out, target.shape[1:])
    diagnostics.update(_stats(initial, final, target, support), iterations=iterations)
    diagnostics["correction_rms"] = (
        float(np.sqrt(np.mean((out - original)[:, valid] ** 2))) if valid.any() else 0.0
    )
    diagnostics["scale_aware"] = method in ("adjoint", "cubic_inverse", "cubic_half")
    return out.astype(np.float32, copy=False), diagnostics
