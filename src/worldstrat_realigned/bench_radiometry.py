"""Independent radiometric matching candidates for benchmark experiments.

This module deliberately never changes the Sentinel-2 array.  A mapping is
fit from a degraded SPOT proxy and an observed four-band Sentinel-2 stack,
then applied to the full-resolution SPOT image.  Every mapping is a plain
JSON-compatible dictionary so benchmark results can be replayed later.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from . import bench_color

COARSE = ("coarse_affine", "coarse_quadratic", "coarse_multiscale")

METHODS = (
    "identity",
    "mean_std",
    "affine",
    "histogram",
    "crossband",
    "local_affine",
    "wide_bias",
    "multiscale",
    "regularized_histogram",
    *bench_color.METHODS,
    *COARSE,
)


def _image(x: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] != 4:
        raise ValueError(f"{name} must have shape (4, height, width), got {x.shape}")
    return x


def _samples(proxy, target, mask):
    p, t = _image(proxy, "proxy"), _image(target, "lr_rgbn")
    m = np.asarray(mask, dtype=bool)
    if m.shape != p.shape[1:]:
        raise ValueError(f"fit_mask must have shape {p.shape[1:]}")
    finite = m & np.isfinite(p).all(0) & np.isfinite(t).all(0)
    return p[:, finite].T.astype(np.float64), t[:, finite].T.astype(np.float64), finite


def _robust_affine(x, y):
    slopes = np.ones(4, dtype=np.float64)
    offsets = np.zeros(4, dtype=np.float64)
    for band in range(4):
        xx, yy = x[:, band], y[:, band]
        if len(xx) < 2 or np.std(xx) < 1e-8:
            offsets[band] = float(np.median(yy)) if len(yy) else 0.0
            continue
        keep = np.ones(len(xx), dtype=bool)
        for _ in range(5):
            A = np.column_stack((xx[keep], np.ones(keep.sum())))
            beta, *_ = np.linalg.lstsq(A, yy[keep], rcond=None)
            residual = yy - (beta[0] * xx + beta[1])
            center = np.median(residual[keep])
            scale = 1.4826 * np.median(np.abs(residual[keep] - center)) + 1e-6
            keep = np.abs(residual - center) <= max(4.0 * scale, 0.005)
            slopes[band], offsets[band] = beta
        if not np.isfinite(slopes[band]) or not 0.02 <= slopes[band] <= 20:
            slopes[band] = 1.0
            offsets[band] = float(np.median(yy - xx))
    return slopes, offsets


def _quantile(x, y, n=128):
    q = np.linspace(0, 1, n)
    xp, yp = np.quantile(x, q), np.quantile(y, q)
    xp, keep = np.unique(xp, return_index=True)
    yp = np.maximum.accumulate(yp[keep])
    if len(xp) == 1:
        xp = np.array([xp[0] - 1e-6, xp[0] + 1e-6])
        yp = np.array([yp[0], yp[0]])
    return xp, yp


def _surface(remaining, finite, sigmas):
    remaining = remaining.copy()
    field = np.zeros((*finite.shape, 4), dtype=np.float32)
    for sigma in sigmas:
        median = np.median(remaining, axis=0)
        bound = np.maximum(
            0.003, 4 * 1.4826 * np.median(np.abs(remaining - median), axis=0)
        )
        samples = np.zeros_like(field)
        samples[finite] = np.clip(remaining, median - bound, median + bound)

        def smooth(v):
            return cv2.GaussianBlur(v, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)

        correction = smooth(samples) / (
            smooth(finite.astype("float32"))[..., None] + 0.045
        )
        field += correction
        remaining -= correction[finite]
    return field


def _mapping(method, x, y, finite):
    if len(x) < 4:
        return {
            "method": "identity",
            "fit_count": int(len(x)),
            "reason": "too_few_samples",
        }
    if method == "identity":
        return {"method": method, "fit_count": int(len(x))}
    if method in ("wide_bias", "multiscale"):
        # An affine response followed by coarse-to-fine residual surfaces.
        # Shrink poorly supported regions toward the coarser estimate.
        slopes, offsets = _robust_affine(x, y)
        sigmas = [15] if method == "wide_bias" else [18, 7, 2.5]
        field = _surface(y - (x * slopes + offsets), finite, sigmas)
        grid = cv2.resize(
            field,
            (min(48, finite.shape[1]), min(48, finite.shape[0])),
            interpolation=cv2.INTER_AREA,
        )
        return dict(
            method=method,
            slopes=slopes.tolist(),
            offsets=offsets.tolist(),
            sigmas=sigmas,
            local_grid=grid.tolist(),
            fit_count=int(len(x)),
        )
    if method == "regularized_histogram":
        slopes, offsets = _robust_affine(x, y)
        curves = []
        for b in range(4):
            xp, yp = _quantile(x[:, b], y[:, b], 32)
            # Anchor the median, constrain extreme local contrast, then blend
            # with a robust affine estimate to retain fine texture in the tails.
            gradient = np.clip(
                np.diff(yp) / np.diff(xp), 0.25 * slopes[b], 3 * slopes[b]
            )
            adjusted = np.r_[0, np.cumsum(gradient * np.diff(xp))]
            adjusted += np.median(yp - adjusted)
            curves.append((xp, 0.5 * (adjusted + slopes[b] * xp + offsets[b])))
        return dict(
            method=method,
            x=[x.tolist() for x, _ in curves],
            y=[y.tolist() for _, y in curves],
            fit_count=int(len(x)),
        )
    if method in ("mean_std",):
        return {
            "method": method,
            "mean_x": x.mean(0).tolist(),
            "std_x": x.std(0).tolist(),
            "mean_y": y.mean(0).tolist(),
            "std_y": y.std(0).tolist(),
            "fit_count": int(len(x)),
        }
    if method in ("affine", "local_affine"):
        slopes, offsets = _robust_affine(x, y)
        out = {
            "method": method,
            "slopes": slopes.tolist(),
            "offsets": offsets.tolist(),
            "fit_count": int(len(x)),
        }
        if method == "local_affine":
            # Smooth residual corrections are estimated only from fit pixels.
            h, w = finite.shape
            pred = x * slopes + offsets
            residual = (y - pred).astype(np.float32)
            field = np.zeros((4, h, w), np.float32)
            field[:, finite] = residual.T
            support = cv2.GaussianBlur(finite.astype(np.float32), (0, 0), 2)
            field = np.stack([cv2.GaussianBlur(a, (0, 0), 2) for a in field])
            # Normalize by nearby fitted support so masked edges do not bias
            # the correction toward zero.
            field /= np.maximum(support[None], 1e-4)
            field[:, support < 1e-3] = 0
            # Store a compact grid and its source shape. Resizing during apply
            # transfers the low-frequency correction to any HR dimensions.
            grid = cv2.resize(
                field.transpose(1, 2, 0),
                (min(32, w), min(32, h)),
                interpolation=cv2.INTER_AREA,
            )
            out.update({"local_grid": grid.tolist(), "local_shape": [h, w]})
        return out
    if method == "histogram":
        curves = [_quantile(x[:, b], y[:, b]) for b in range(4)]
        return {
            "method": method,
            "x": [a.tolist() for a, _ in curves],
            "y": [b.tolist() for _, b in curves],
            "fit_count": int(len(x)),
        }
    if method == "crossband":
        X = np.column_stack((x, np.ones(len(x))))
        # A diagonal prior allows response correction while strongly
        # discouraging hue-changing cross-band mixing.
        prior = np.zeros((5, 4), dtype=np.float64)
        prior[:4] = np.eye(4)
        penalty = np.full((5, 4), 0.08, dtype=np.float64)
        penalty[np.diag_indices(4)] = 0.002
        penalty[-1] = 0.002
        weights = np.ones(len(x), dtype=np.float64)
        beta = prior.copy()
        for _ in range(5):
            weighted = X * weights[:, None]
            lhs = X.T @ weighted
            rhs = X.T @ (y * weights[:, None])
            for band in range(4):
                regularizer = np.diag(penalty[:, band] * len(x))
                beta[:, band] = np.linalg.solve(
                    lhs + regularizer + np.eye(5) * 1e-8,
                    rhs[:, band] + penalty[:, band] * len(x) * prior[:, band],
                )
            residual = np.sqrt(np.mean((X @ beta - y) ** 2, axis=1))
            center = np.median(residual)
            scale = 1.4826 * np.median(np.abs(residual - center)) + 1e-5
            weights = np.minimum(1.0, 2.5 * scale / np.maximum(residual, 1e-8))
        diag = np.clip(beta[np.diag_indices(4)], 0.02, 1.25)
        beta[:4] = np.clip(beta[:4], -0.25, 0.25)
        beta[np.diag_indices(4)] = diag
        return {
            "method": method,
            "coefficients": beta.tolist(),
            "fit_count": int(len(x)),
            "ridge": 0.08,
            "offdiag_limit": 0.25,
            "robust": True,
        }
    raise ValueError(f"Unknown method {method!r}. Choose from {METHODS}")


def fit(
    proxy: np.ndarray, lr_rgbn: np.ndarray, fit_mask: np.ndarray, method: str = "affine"
) -> dict[str, Any]:
    """Fit one candidate using only finite pixels selected by ``fit_mask``."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}. Choose from {METHODS}")
    if method in bench_color.METHODS:
        return bench_color.fit(proxy, lr_rgbn, fit_mask, method)
    x, y, finite = _samples(proxy, lr_rgbn, fit_mask)
    if method in COARSE:
        # Transfer colour only at the LR scale. SPOT high frequencies retain
        # their own per-band gains, with no nonlinear mixing of HR texture.
        color = "adaptive_affine" if method == "coarse_affine" else "quadratic"
        model = bench_color.fit(proxy, lr_rgbn, finite, color)
        if model["method"] != color:
            return model
        slopes, offsets = _robust_affine(x, y)
        predicted = bench_color.apply(proxy, model).transpose(1, 2, 0)
        coarse = proxy.transpose(1, 2, 0) * slopes + offsets
        field = predicted - coarse
        if method == "coarse_multiscale":
            field += _surface(y - predicted[finite], finite, [18, 7, 2.5])
        return dict(
            method=method,
            fit_count=len(x),
            slopes=slopes.tolist(),
            offsets=offsets.tolist(),
            local_grid=field.astype("float32").tolist(),
        )
    return _mapping(method, x, y, finite)


def _interp(values, xp, yp):
    values = np.asarray(values, dtype=np.float32)
    out = np.interp(values, xp, yp).astype(np.float32)
    if len(xp) > 1:
        low, high = values < xp[0], values > xp[-1]
        out[low] = yp[0] + (values[low] - xp[0]) * (yp[1] - yp[0]) / (
            xp[1] - xp[0] + 1e-12
        )
        out[high] = yp[-1] + (values[high] - xp[-1]) * (yp[-1] - yp[-2]) / (
            xp[-1] - xp[-2] + 1e-12
        )
    return out


def apply(hr: np.ndarray, mapping: dict[str, Any]) -> np.ndarray:
    """Apply a benchmark mapping to CHW HR reflectance without resampling."""
    method = mapping.get("method", "identity")
    if method in bench_color.METHODS:
        return bench_color.apply(hr, mapping)
    image = _image(hr, "hr").copy()
    if method == "identity":
        return image
    if method == "mean_std":
        sx = np.maximum(np.asarray(mapping["std_x"], dtype=np.float32), 1e-6)
        return (
            image - np.asarray(mapping["mean_x"], dtype=np.float32)[:, None, None]
        ) / sx[:, None, None] * np.asarray(mapping["std_y"], dtype=np.float32)[
            :, None, None
        ] + np.asarray(
            mapping["mean_y"], dtype=np.float32
        )[
            :, None, None
        ]
    if method in ("affine", "local_affine", "wide_bias", "multiscale", *COARSE):
        out = (
            image * np.asarray(mapping["slopes"], dtype=np.float32)[:, None, None]
            + np.asarray(mapping["offsets"], dtype=np.float32)[:, None, None]
        )
        if mapping.get("local_grid") is not None:
            grid = np.asarray(mapping["local_grid"], dtype=np.float32)
            corr = np.stack(
                [
                    cv2.resize(
                        grid[..., b],
                        (image.shape[2], image.shape[1]),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    for b in range(4)
                ]
            )
            out += corr
        return out
    if method in ("histogram", "regularized_histogram"):
        return np.stack(
            [
                _interp(
                    image[b], np.asarray(mapping["x"][b]), np.asarray(mapping["y"][b])
                )
                for b in range(4)
            ]
        )
    if method == "crossband":
        flat = image.reshape(4, -1).T
        out = np.column_stack((flat, np.ones(len(flat)))) @ np.asarray(
            mapping["coefficients"], dtype=np.float32
        )
        return out.T.reshape(image.shape).astype(np.float32, copy=False)
    raise ValueError(f"Unknown mapping method {method!r}")
