"""Per-scene radiometric harmonisation for SPOT RGB-NIR and Sentinel-2.

The SPOT image has four bands which correspond approximately to S2 B04, B03,
B02 and B08.  This module deliberately only fits those common bands.  It does
not invent values for the remaining Sentinel-2 bands.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def comparison_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    """Return robust, JSON-safe metrics for arrays shaped (N, C)."""
    if pred.size == 0:
        return {
            "mae": None,
            "rmse": None,
            "bias": None,
            "correlation": None,
            "sam_deg": None,
            "psnr": None,
            "ssim": None,
        }
    d = pred - target
    mae = float(np.mean(np.abs(d)))
    rmse = float(np.sqrt(np.mean(d * d)))
    bias = float(np.mean(d))
    if pred.shape[0] > 1 and np.ptp(pred) > 0 and np.ptp(target) > 0:
        corr = np.corrcoef(pred.reshape(-1), target.reshape(-1))[0, 1]
        corr = float(corr) if np.isfinite(corr) else None
    else:
        corr = None
    denom = np.linalg.norm(pred, axis=1) * np.linalg.norm(target, axis=1)
    good = denom > 1e-10
    if np.any(good):
        cos = np.sum(pred[good] * target[good], axis=1) / denom[good]
        sam = float(np.degrees(np.mean(np.arccos(np.clip(cos, -1.0, 1.0)))))
    else:
        sam = None
    # Keep manifests JSON-safe. A perfect fit has undefined/infinite PSNR for
    # practical purposes, so represent it as null instead of Infinity.
    psnr = float(20.0 * np.log10(1.0 / rmse)) if 0.0 < rmse < 1.0 else None
    return {
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "correlation": corr,
        "sam_deg": sam,
        "psnr": psnr,
        "ssim": None,
    }


def _as_chw(x: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"{name} must have shape (channels, height, width)")
    return x


def _normalise_proxy(proxy: np.ndarray) -> tuple[np.ndarray, float]:
    # DN / 10,000 is a numerical starting point, not a sensor calibration.
    # Record the scale so the fitted transform can be replayed on the raw DN.
    finite = proxy[np.isfinite(proxy)]
    scale = 10000.0 if finite.size and float(np.percentile(finite, 99)) > 2.0 else 1.0
    return proxy / scale, scale


def _linear_fit(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust per-channel affine fit, returning slope and intercept."""
    slopes = np.ones(x.shape[1], dtype=np.float64)
    offsets = np.zeros(x.shape[1], dtype=np.float64)
    constant = np.zeros(x.shape[1], dtype=bool)
    for band in range(x.shape[1]):
        xx, yy = x[:, band].astype(np.float64), y[:, band].astype(np.float64)
        ok = np.isfinite(xx) & np.isfinite(yy)
        xx, yy = xx[ok], yy[ok]
        if xx.size < 8 or np.std(xx) < 1e-7:
            offsets[band] = float(np.median(yy)) if yy.size else 0.0
            constant[band] = True
            continue
        keep = np.ones(xx.size, dtype=bool)
        for _ in range(3):
            A = np.column_stack((xx[keep], np.ones(np.count_nonzero(keep))))
            beta, *_ = np.linalg.lstsq(A, yy[keep], rcond=None)
            resid = yy - (beta[0] * xx + beta[1])
            med = np.median(resid[keep])
            mad = np.median(np.abs(resid[keep] - med)) + 1e-7
            keep = np.abs(resid - med) <= max(4.0 * 1.4826 * mad, 0.01)
            slopes[band], offsets[band] = beta
        # A negative or extreme gain is evidence of a failed cross-sensor fit.
        # A gain outside this range is generally a failed fit between a
        # saturated/unmasked band and a reflectance band. Keep a conservative
        # numerical fallback and report it to the caller.
        if not np.isfinite(slopes[band]) or slopes[band] < 0.1 or slopes[band] > 3.0:
            slopes[band] = 1.0
            offsets[band] = float(np.median(yy - xx))
            constant[band] = True
    return slopes, offsets, constant


def _texture_score(pred: np.ndarray, target: np.ndarray) -> float:
    """Ratio of spatial gradient energy to target gradient energy."""
    if pred.size == 0:
        return 0.0
    # Inputs are N,C vectors from a regular image only in the usual path. A
    # channel-wise global spread is a stable fallback for irregular masks.
    a = float(np.mean(np.std(pred, axis=0)))
    b = float(np.mean(np.std(target, axis=0)))
    return a / (b + 1e-7)


def _ssim_global(pred: np.ndarray, target: np.ndarray) -> float | None:
    """Small dependency-free global SSIM averaged over channels."""
    if pred.size == 0:
        return None
    vals = []
    for b in range(pred.shape[1]):
        x, y = pred[:, b], target[:, b]
        vx, vy = float(np.var(x)), float(np.var(y))
        c1, c2 = 0.01**2, 0.03**2
        num = (2 * float(np.mean(x)) * float(np.mean(y)) + c1) * (
            2 * float(np.cov(x, y, bias=True)[0, 1]) + c2
        )
        den = (float(np.mean(x)) ** 2 + float(np.mean(y)) ** 2 + c1) * (vx + vy + c2)
        vals.append(num / den if den else 1.0)
    return float(np.mean(vals))


def _quantile_lut(
    x: np.ndarray, y: np.ndarray, n: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    q = np.linspace(0.0, 1.0, n)
    xp = np.quantile(x, q).astype(np.float32)
    yp = np.quantile(y, q).astype(np.float32)
    # np.interp requires non-decreasing x. Collapse duplicate source bins.
    xp_unique, indices = np.unique(xp, return_index=True)
    yp_unique = yp[indices]
    return xp_unique, np.maximum.accumulate(yp_unique)


def _predict_linear(
    x: np.ndarray, slopes: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    return x * slopes[None, :] + offsets[None, :]


def _interp_extrap(values: np.ndarray, xp: np.ndarray, yp: np.ndarray) -> np.ndarray:
    """Monotonic interpolation with linear tails, never endpoint saturation."""
    if xp.size < 2:
        return np.full_like(values, yp[0] if yp.size else 0.0, dtype=np.float32)
    out = np.interp(values, xp, yp)
    lo = values < xp[0]
    hi = values > xp[-1]
    out[lo] = yp[0] + (values[lo] - xp[0]) * (yp[1] - yp[0]) / (xp[1] - xp[0] + 1e-12)
    out[hi] = yp[-1] + (values[hi] - xp[-1]) * (yp[-1] - yp[-2]) / (
        xp[-1] - xp[-2] + 1e-12
    )
    return out


def fit(
    proxy: np.ndarray, lr_rgbn: np.ndarray, valid: np.ndarray, *, detailed: bool = True
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit a scene-specific SPOT-to-S2 RGBN mapping.

    ``proxy`` is an HR image degraded to the LR grid. It may be DN (normally
    uint16-like values in a float array) or reflectance. ``lr_rgbn`` is
    reflectance in approximately ``[0, 1]``. Use spatial blocks for fitting,
    model selection and evaluation.
    """
    p, lr = _as_chw(proxy, "proxy"), _as_chw(lr_rgbn, "lr_rgbn")
    if p.shape != lr.shape:
        raise ValueError("proxy and lr_rgbn must have the same CHW shape")
    v = np.asarray(valid, dtype=bool)
    if v.shape != p.shape[1:]:
        raise ValueError("valid must have shape (height, width)")
    pn, source_scale = _normalise_proxy(p)
    finite = np.all(np.isfinite(pn) & np.isfinite(lr), axis=0)
    valid0 = v & finite
    ys, xs = np.nonzero(valid0)
    if ys.size < 32:
        mapping = {
            "version": 1,
            "source_scale": float(source_scale),
            "method": "identity",
            "coefficients": [[1.0, 0.0]] * p.shape[0],
            "lut": None,
        }
        return mapping, {
            "spectral_reliable": False,
            "spectral_method": "identity",
            "n_valid": int(ys.size),
            "n_fit": 0,
            "n_selection": 0,
            "n_eval": 0,
            "constant_band": [True] * p.shape[0],
            "per_band": [
                {
                    "mae": None,
                    "rmse": None,
                    "bias": None,
                    "correlation": None,
                    "psnr": None,
                }
                for _ in range(p.shape[0])
            ],
            "sam_before_deg": None,
            "sam_deg": None,
            "mae": None,
            "mae_before": None,
            "rmse_before": None,
            "rmse": None,
            "bias": None,
            "correlation": None,
            "psnr": None,
            "ssim": None,
        }

    vals_x = pn[:, ys, xs].T.astype(np.float64)
    vals_y = lr[:, ys, xs].T.astype(np.float64)
    # Assign whole 16x16 blocks to train, selection and final evaluation. This
    # prevents adjacent pixels leaking the same buildings/roads across splits.
    by, bx = ys // 16, xs // 16
    block_hash = (by.astype(np.int64) * 73856093) ^ (bx.astype(np.int64) * 19349663)
    group = np.mod(block_hash, 10)
    train, selection, test = group < 6, (group >= 6) & (group < 8), group >= 8
    if train.sum() < 8 or test.sum() < 2:
        order = np.argsort(block_hash, kind="stable")
        train = np.zeros(ys.size, bool)
        test = np.zeros(ys.size, bool)
        selection = np.zeros(ys.size, bool)
        train[order[: max(8, ys.size * 3 // 5)]] = True
        test[order[max(8, ys.size * 3 // 5) :]] = True
    # Never use the final evaluation pixels to choose a mapping. Tiny scenes
    # use the fit pixels for diagnostics and disable LUT selection entirely.
    selection_is_fit_fallback = False
    if selection.sum() < 2:
        selection = train.copy()
        selection_is_fit_fallback = True
    train_x, train_y = vals_x[train], vals_y[train]
    select_x, select_y = vals_x[selection], vals_y[selection]
    test_x, test_y = vals_x[test], vals_y[test]
    slopes, offsets, constant = _linear_fit(train_x, train_y)
    select_linear = _predict_linear(select_x, slopes, offsets)
    pred = _predict_linear(test_x, slopes, offsets)
    before = comparison_metrics(test_x, test_y)
    after_linear = comparison_metrics(pred, test_y)

    method = "linear"
    # Allow less flexible, colour-preserving gains for scenes where free
    # per-band offsets overfit shadows or changes in land cover.
    if not selection_is_fit_fallback and detailed:
        baseline = comparison_metrics(select_linear, select_y)
        raw_score = comparison_metrics(select_x, select_y)
        ratio = np.clip(
            np.median(train_y / np.maximum(train_x, 1e-4), axis=0), 0.1, 3.0
        )
        for label, gain in (
            ("gain", ratio),
            ("shared_gain", np.full_like(ratio, np.median(ratio))),
        ):
            candidate_metrics = comparison_metrics(select_x * gain, select_y)
            angle = candidate_metrics["sam_deg"]
            best = baseline["sam_deg"]
            if angle is None or best is None or raw_score["sam_deg"] is None:
                continue
            # A small amplitude trade-off is allowed only for a clear angular gain.
            if (
                angle < best * 0.95
                and candidate_metrics["mae"] <= baseline["mae"] * 1.10
                or (
                    best > raw_score["sam_deg"]
                    and angle <= raw_score["sam_deg"] + 1e-6
                    and candidate_metrics["mae"] < raw_score["mae"]
                )
            ):
                method = label
                slopes, offsets = gain, np.zeros_like(gain)
                select_linear = select_x * gain
                pred = test_x * gain
                baseline = candidate_metrics
    luts: list[dict[str, list[float]]] | None = None
    chosen_pred = pred
    # Quantile transfer is useful for multiplicative/nonlinear sensor response,
    # but is selected only on held-out pixels and only for a clear improvement.
    use_lut = (
        detailed
        and train_x.shape[0] >= 32
        and select_x.shape[0] >= 32
        and not selection_is_fit_fallback
    )
    if use_lut:
        candidate: list[tuple[np.ndarray, np.ndarray]] = []
        select_lut = np.empty_like(select_x)
        lut_pred = np.empty_like(test_x)
        for b in range(p.shape[0]):
            xp, yp = _quantile_lut(train_x[:, b], train_y[:, b])
            candidate.append((xp, yp))
            select_lut[:, b] = _interp_extrap(select_x[:, b], xp, yp)
            lut_pred[:, b] = _interp_extrap(test_x[:, b], xp, yp)
        lm = comparison_metrics(select_lut, select_y)
        linear_sel = comparison_metrics(select_linear, select_y)
        # LUT selection must improve both angular and absolute errors. A global
        # spread check prevents a quantile mapping from erasing HR texture.
        lut_texture = _texture_score(select_lut, select_y)
        linear_texture = _texture_score(select_linear, select_y)
        sam_improved = (
            lm["sam_deg"] is not None
            and linear_sel["sam_deg"] is not None
            and lm["sam_deg"] < linear_sel["sam_deg"] * 0.99
        )
        mae_improved = (
            lm["mae"] is not None
            and linear_sel["mae"] is not None
            and lm["mae"] < linear_sel["mae"] * 0.99
        )
        texture_ok = 0.75 <= (lut_texture / (linear_texture + 1e-7)) <= 1.35
        stable_tails = all(
            len(xp) > 1
            and np.max(np.diff(yp) / np.diff(xp)) < 6
            and np.min(np.diff(yp) / np.diff(xp)) > 0.02
            for xp, yp in candidate
        )
        if sam_improved and mae_improved and texture_ok and stable_tails:
            method = "quantile_lut"
            chosen_pred = lut_pred
            luts = [
                {"x": xp.astype(float).tolist(), "y": yp.astype(float).tolist()}
                for xp, yp in candidate
            ]

    final = comparison_metrics(chosen_pred, test_y)
    mapping = {
        "version": 1,
        "source_scale": float(source_scale),
        "method": method,
        "coefficients": [
            [float(slopes[i]), float(offsets[i])] for i in range(p.shape[0])
        ],
        "lut": luts,
    }
    reliable = bool(
        ys.size >= 64
        and not np.any(constant)
        and final["sam_deg"] is not None
        and final["sam_deg"] <= 10.0
        and final["mae"] is not None
        and final["mae"] < 0.15
    )
    per_band = []
    for b in range(p.shape[0]):
        bm = comparison_metrics(chosen_pred[:, b : b + 1], test_y[:, b : b + 1])
        per_band.append(
            {k: bm[k] for k in ("mae", "rmse", "bias", "correlation", "psnr")}
        )
    metrics: dict[str, Any] = {
        "spectral_reliable": reliable,
        "spectral_method": method,
        "n_valid": int(ys.size),
        "n_fit": int(train_x.shape[0]),
        "n_selection": int(select_x.shape[0]),
        "n_eval": int(test_x.shape[0]),
        "constant_band": [bool(x) for x in constant],
        "per_band": per_band,
        "sam_deg": final["sam_deg"],
        "mae": final["mae"],
        "rmse": final["rmse"],
        "bias": final["bias"],
        "correlation": final["correlation"],
        "psnr": final["psnr"],
        "sam_before_deg": before["sam_deg"],
        "mae_before": before["mae"],
        "rmse_before": before["rmse"],
        "sam_linear_deg": after_linear["sam_deg"],
        "mae_linear": after_linear["mae"],
        "rmse_linear": after_linear["rmse"],
        "ssim": _ssim_global(chosen_pred, test_y),
    }
    if not detailed:
        # Keep candidate processing cheap, while retaining the fields consumed by
        # manifest writers.
        metrics = {
            k: metrics[k]
            for k in (
                "spectral_reliable",
                "spectral_method",
                "n_valid",
                "sam_deg",
                "mae",
                "rmse",
                "bias",
                "correlation",
                "constant_band",
                "per_band",
            )
        }
    return mapping, metrics


def apply(hr: np.ndarray, mapping: dict[str, Any]) -> np.ndarray:
    """Apply a fitted mapping to CHW HR data and return float32 reflectance."""
    x = _as_chw(hr, "hr").astype(np.float32) / float(mapping.get("source_scale", 1.0))
    method = mapping.get("method", "linear")
    out = np.empty_like(x, dtype=np.float32)
    lut = mapping.get("lut")
    for b in range(x.shape[0]):
        if method == "quantile_lut" and lut and b < len(lut):
            xp, yp = np.asarray(lut[b]["x"], dtype=np.float32), np.asarray(
                lut[b]["y"], dtype=np.float32
            )
            out[b] = _interp_extrap(x[b].reshape(-1), xp, yp).reshape(x[b].shape)
        else:
            slope, offset = mapping.get("coefficients", [[1.0, 0.0]] * x.shape[0])[b]
            out[b] = x[b] * float(slope) + float(offset)
    return out
