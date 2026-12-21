"""Per-scene multivariate colour matching alternatives.

These candidates are deliberately statistical.  They fit only the supplied
scene mask and have no state shared between scenes.  ``proxy`` and ``hr`` are
four-band reflectance arrays in the caller's units, while ``lr_rgbn`` is the
corresponding Sentinel-2 observation on the common LR grid.
"""

from __future__ import annotations

from typing import Any

import numpy as np

METHODS = ("covariance_ot", "adaptive_affine", "quadratic")


def _array(x: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(x, dtype=np.float32)
    if value.ndim != 3 or value.shape[0] != 4:
        raise ValueError(
            f"{name} must have shape (4, height, width), got {value.shape}"
        )
    return value


def _samples(proxy, target, mask):
    p, t = _array(proxy, "proxy"), _array(target, "lr_rgbn")
    m = np.asarray(mask, dtype=bool)
    if m.shape != p.shape[1:]:
        raise ValueError(f"fit_mask must have shape {p.shape[1:]}")
    keep = m & np.isfinite(p).all(0) & np.isfinite(t).all(0)
    return p[:, keep].T.astype(np.float64), t[:, keep].T.astype(np.float64)


def _sqrt(matrix: np.ndarray, inverse: bool = False) -> np.ndarray:
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    values = np.maximum(values, 1e-14)
    values = 1 / np.sqrt(values) if inverse else np.sqrt(values)
    return (vectors * values) @ vectors.T


def _huber_weights(residual: np.ndarray) -> np.ndarray:
    magnitude = np.sqrt(np.mean(residual * residual, axis=1))
    center = np.median(magnitude)
    scale = 1.4826 * np.median(np.abs(magnitude - center)) + 1e-5
    return np.minimum(1.0, 2.5 * scale / np.maximum(magnitude, 1e-8))


def _bounds(y: np.ndarray) -> tuple[list[float], list[float]]:
    lo = np.quantile(y, 0.002, axis=0)
    hi = np.quantile(y, 0.998, axis=0)
    spread = np.maximum(hi - lo, 0.02)
    return (lo - 0.25 * spread).tolist(), (hi + 0.25 * spread).tolist()


def fit(
    proxy: np.ndarray, lr_rgbn: np.ndarray, fit_mask: np.ndarray, method: str
) -> dict[str, Any]:
    """Fit a colour mapping using only finite pixels selected by ``fit_mask``."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}. Choose from {METHODS}")
    x, y = _samples(proxy, lr_rgbn, fit_mask)
    if len(x) < 8:
        return {
            "method": "identity",
            "fit_count": int(len(x)),
            "reason": "too_few_samples",
        }
    mx, my = x.mean(0), y.mean(0)
    if method == "covariance_ot":
        cx = np.cov(x, rowvar=False) + np.eye(4) * 1e-5
        cy = np.cov(y, rowvar=False) + np.eye(4) * 1e-5
        root = _sqrt(cx)
        transform = _sqrt(root @ cy @ root)
        transform = _sqrt(cx, inverse=True) @ transform @ _sqrt(cx, inverse=True)
        return {
            "method": method,
            "mean_x": mx.tolist(),
            "mean_y": my.tolist(),
            "transform": transform.tolist(),
            "fit_count": int(len(x)),
            "bounds": _bounds(y),
        }
    # Standardize each source band before ridge regularization. On dark
    # scenes an unscaled penalty can overwhelm the entire data term.
    center = np.median(x, axis=0)
    scale = np.maximum(1.4826 * np.median(abs(x - center), axis=0), 0.003)
    z = (x - center) / scale
    X = _features(z, method)
    prior = np.zeros((X.shape[1], 4))
    prior[:4] = np.diag(scale)
    penalty = np.full_like(prior, 0.12)
    penalty[np.diag_indices(4)] = 0.004
    penalty[-1] = 0
    if method == "quadratic":
        penalty[4:8] = 0.35
    weights = np.ones(len(x))
    beta = prior.copy()
    for _ in range(6):
        lhs = X.T @ (X * weights[:, None])
        rhs = X.T @ (y * weights[:, None])
        for band in range(4):
            reg = np.diag(penalty[:, band] * weights.sum())
            beta[:, band] = np.linalg.solve(
                lhs + reg, rhs[:, band] + reg @ prior[:, band]
            )
        weights = _huber_weights(X @ beta - y)
    return dict(
        method=method,
        coefficients=beta.tolist(),
        fit_count=int(len(x)),
        center=center.tolist(),
        scale=scale.tolist(),
        bounds=_bounds(y),
        robust=True,
    )


def _features(z, method):
    parts = [z]
    if method == "quadratic":
        # Continue each square linearly outside 2.5 robust deviations.
        k = np.clip(z, -2.5, 2.5)
        parts.append(k * (2 * z - k))
    return np.column_stack([*parts, np.ones(len(z), dtype=z.dtype)])


def apply(hr: np.ndarray, mapping: dict[str, Any]) -> np.ndarray:
    """Apply a fitted mapping to full-resolution HR and return float32 CHW."""
    image = _array(hr, "hr")
    method = mapping.get("method", "identity")
    if method == "identity":
        return image.copy()
    x = image.reshape(4, -1).T
    if method == "covariance_ot":
        out = (x - np.asarray(mapping["mean_x"], dtype="float32")) @ np.asarray(
            mapping["transform"], dtype="float32"
        ).T
        out += np.asarray(mapping["mean_y"], dtype="float32")
    elif method in ("adaptive_affine", "quadratic"):
        z = (x - np.asarray(mapping["center"], dtype="float32")) / np.asarray(
            mapping["scale"], dtype="float32"
        )
        out = _features(z, method) @ np.asarray(
            mapping["coefficients"], dtype=np.float32
        )
    else:
        raise ValueError(f"Unknown mapping method {method!r}")
    out = out.T.reshape(image.shape)
    lo, hi = (np.asarray(v, dtype=np.float32)[:, None, None] for v in mapping["bounds"])
    return np.clip(out, lo, hi).astype(np.float32, copy=False)
