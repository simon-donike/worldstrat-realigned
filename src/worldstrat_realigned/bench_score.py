"""Common masks and evaluation operators for all alignment experiments."""

from __future__ import annotations

import cv2
import numpy as np

from . import registration, source


def blocks(tile, clear, rotation=0):
    """Three disjoint sets of spatial blocks, with a guard around held-out pixels."""
    h, w = clear.shape
    y, x = np.indices((h, w))
    i, j = 5 * y // h, 5 * x // w
    fold = (2 * i + j + int(source.key(tile)[:4], 16) + rotation) % 5
    inner = (y >= 9) & (x >= 9) & (y < h - 9) & (x < w - 9)
    # Exclude two pixels on either side of block boundaries for scoring.
    central = (abs((5 * y / h) % 1 - 0.5) < 0.42) & (abs((5 * x / w) % 1 - 0.5) < 0.42)
    valid = cv2.erode(clear.astype("uint8"), np.ones((3, 3), np.uint8)) > 0
    fit = (
        valid
        & inner
        & (cv2.erode((fold >= 2).astype("uint8"), np.ones((5, 5), np.uint8)) > 0)
    )
    tune = valid & inner & central & (fold == 1)
    test = valid & inner & central & (fold == 0)
    return fit, tune, test


def blind(target, fit):
    """Fill all withheld LR values using nearby fit pixels for feature extraction."""
    # The matchers also receive fit as the mask for valid keypoints.
    weight = cv2.GaussianBlur(fit.astype("float32"), (0, 0), 8)
    values = np.stack(
        [cv2.GaussianBlur(np.where(fit, b, 0), (0, 0), 8) for b in target]
    )
    approx = values / np.maximum(weight, 1e-8)
    return np.where(fit[None], target, approx).astype("float32")


def area(hr, shape):
    return np.stack(
        [cv2.resize(b, shape[::-1], interpolation=cv2.INTER_AREA) for b in hr]
    )


def fixed_psf(image):
    return np.stack([cv2.GaussianBlur(b, (5, 5), 0.52) for b in image])


def _median_shift(a, b, mask):
    """Check withheld local edges independently of the matcher's feature locations."""
    h, w = mask.shape
    aa = registration._feature(a, mask)
    bb = registration._feature(b, mask)
    aa -= cv2.GaussianBlur(aa, (0, 0), 2.5)
    bb -= cv2.GaussianBlur(bb, (0, 0), 2.5)
    norms = []
    # Ensure each template and search region lie wholly in a held-out block.
    for i in range(5):
        for j in range(5):
            cy, cx = round((i + 0.5) * h / 5), round((j + 0.5) * w / 5)
            cy = max(20, min(h - 20, cy))
            cx = max(20, min(w - 20, cx))
            if not mask[cy - 10 : cy + 10, cx - 10 : cx + 10].all():
                continue
            template = aa[cy - 7 : cy + 7, cx - 7 : cx + 7]
            field = bb[cy - 10 : cy + 10, cx - 10 : cx + 10]
            if template.std() < 0.04:
                continue
            c = cv2.matchTemplate(field, template, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (x, y) = cv2.minMaxLoc(c)
            if peak < 0.45 or not (0 < x < 6 and 0 < y < 6):
                continue
            dx = x - 3 + registration._peak(c[y, x - 1 : x + 2])
            dy = y - 3 + registration._peak(c[y - 1 : y + 2, x])
            norms.append(np.hypot(dx, dy))
    return {
        "check_windows": len(norms),
        "shift_lr": float(np.median(norms)) if norms else None,
        "edge_ncc": registration._ncc(aa, bb, mask),
    }


def detail(image, valid):
    """Sample horizontal and vertical single-HR-pixel differences every fourth pixel."""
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


def metrics(image, raw_detail, valid, target, folds):
    """Use one independent area operator and one fixed PSF for every candidate."""
    fit, tune, test = folds
    if not np.isfinite(image).all():
        raise ValueError("Nonfinite target candidate")
    # Simulate the actual release encoder, including quantization and clipping.
    encoded = np.rint(np.clip(image * 10000, 0, 65535)) * np.float32(0.0001)
    encoded[:, ~valid] = 0
    reduced = area(encoded, target.shape[1:])
    blurred = fixed_psf(reduced)
    err = reduced - target
    diff = err[:, test].astype(float)
    expected = target[:, test].T.astype(float)
    actual = reduced[:, test].T.astype(float)
    denom = np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1)
    ok = denom > 1e-10
    cos = (actual[ok] * expected[ok]).sum(axis=1) / denom[ok]
    return {
        "mae": float(np.abs(diff).mean()),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "sam_deg": (
            float(np.degrees(np.mean(np.arccos(np.clip(cos, -1, 1)))))
            if ok.any()
            else None
        ),
        "sam_pixels": int(ok.sum()),
        "p95_abs": float(np.percentile(abs(diff), 95)),
        **{
            f"mae_{key}": float(abs(d).mean())
            for key, d in zip(("red", "green", "blue", "nir"), diff)
        },
        "signed_bias": float(diff.mean()),
        "psf_mae": float(np.abs(blurred[:, test] - target[:, test]).mean()),
        "fit_mae": float(np.abs(err[:, fit]).mean()),
        "tune_mae": float(np.abs(err[:, tune]).mean()),
        "clipped": float(
            np.count_nonzero(((image < 0) | (image > 6.5535)) & valid[None])
            / (4 * valid.sum())
        ),
        **compare_detail(raw_detail, detail(encoded, valid)),
        **_median_shift(blurred, target, test),
    }
