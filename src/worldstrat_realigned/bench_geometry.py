"""Experimental spatial registration methods for benchmark comparisons.

These methods are deliberately isolated from the production selector. Each
method either returns its estimate and diagnostics or an explicit failure.
Returned matrices use the same forward source-to-destination convention as
``registration.warp``.
"""

from __future__ import annotations

import cv2
import numpy as np

from .registration import _feature, _ncc, warp

METHODS = ("phase", "ecc_translation", "ecc_affine", "sift_ransac", "dense_local")


def _check(proxy, lr_rgbn, valid):
    proxy = np.asarray(proxy, dtype=np.float32)
    lr = np.asarray(lr_rgbn, dtype=np.float32)
    if proxy.shape != lr.shape or proxy.ndim != 3 or proxy.shape[0] != 4:
        raise ValueError("proxy and lr_rgbn must both have shape (4, height, width)")
    mask = np.array(valid, dtype=bool, copy=True)
    if mask.shape != proxy.shape[1:]:
        raise ValueError("valid must match the image grid")
    mask &= np.isfinite(proxy).all(0) & np.isfinite(lr).all(0)
    if mask.sum() < 64:
        raise ValueError("fewer than 64 valid pixels")
    return proxy, lr, mask


def _images(proxy, lr, mask):
    src = _feature(proxy, mask)
    dst = _feature(lr, mask)
    # High-pass features reduce the influence of cross-sensor gain and bias.
    src = src - cv2.GaussianBlur(src, (0, 0), 1.2)
    dst = dst - cv2.GaussianBlur(dst, (0, 0), 1.2)
    return src, dst


def _score(src, dst, mask, matrix):
    h, w = mask.shape
    shifted = cv2.warpAffine(
        src, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    overlap = mask & (
        cv2.warpAffine(mask.astype("uint8"), matrix, (w, h), flags=cv2.INTER_NEAREST)
        > 0
    )
    return _ncc(src, dst, overlap), _ncc(shifted, dst, overlap), int(overlap.sum())


def _phase(src, dst, mask):
    h, w = mask.shape
    window = cv2.createHanningWindow((w, h), cv2.CV_32F) * mask
    shift, response = cv2.phaseCorrelate(src * window, dst * window)
    if not np.isfinite(shift).all() or np.linalg.norm(shift) > 12 or response < 0.025:
        return None, {"success": False, "reason": "unreliable_phase"}
    return np.array([[1, 0, shift[0]], [0, 1, shift[1]]], dtype=np.float32), {
        "success": True,
        "response": float(response),
    }


def _ecc(src, dst, mask, motion):
    initial, _ = _phase(src, dst, mask)
    # With src as the template, ECC estimates a mapping from src into dst.
    # Fail explicitly instead of counting a phase-only result as an ECC success.
    candidates = []
    for seed in (
        [initial, np.eye(2, 3, dtype="float32")]
        if initial is not None
        else [np.eye(2, 3, dtype="float32")]
    ):
        matrix = seed.copy()
        for scale in (0.5, 1.0):
            size = tuple(max(1, round(n * scale)) for n in src.shape[::-1])
            ref = cv2.resize(src, size, interpolation=cv2.INTER_AREA)
            observed = cv2.resize(dst, size, interpolation=cv2.INTER_AREA)
            keep = cv2.resize(
                mask.astype("uint8") * 255, size, interpolation=cv2.INTER_NEAREST
            )
            grid = np.array(
                [
                    [size[0] / src.shape[1], 0, 0],
                    [0, size[1] / src.shape[0], 0],
                    [0, 0, 1],
                ],
                float,
            )
            grid[:2, 2] = (grid.diagonal()[:2] - 1) / 2
            start = (grid @ np.vstack([matrix, [0, 0, 1]]) @ np.linalg.inv(grid))[
                :2
            ].astype("float32")
            try:
                corr, result = cv2.findTransformECC(
                    ref,
                    observed,
                    start,
                    motion,
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6),
                    keep,
                    3,
                )
            except cv2.error:
                continue
            matrix = (np.linalg.inv(grid) @ np.vstack([result, [0, 0, 1]]) @ grid)[:2]
            if (
                np.linalg.norm(matrix[:, 2]) > 15
                or np.max(abs(matrix[:, :2] - np.eye(2))) > 0.06
            ):
                continue
            before, after, overlap = _score(src, dst, mask, matrix)
            if before is not None and after is not None and after > before:
                candidates.append(
                    (
                        after,
                        matrix,
                        {
                            "success": True,
                            "ecc": float(corr),
                            "ncc_before": before,
                            "ncc_after": after,
                            "overlap_pixels": overlap,
                            "scale": scale,
                        },
                    )
                )
    if not candidates:
        return None, {"success": False, "reason": "ecc_no_accepted_solution"}
    _, matrix, meta = max(candidates, key=lambda x: x[0])
    return matrix, meta


def _sift(src, dst, mask):
    # SIFT is available in the pinned OpenCV build. Match ratio-tested,
    # descriptors and robustly fit a bounded affine.
    detector = cv2.SIFT_create(nfeatures=1200, contrastThreshold=0.01)
    scale = 255.0 / max(
        float(np.percentile(np.abs(np.r_[src[mask], dst[mask]]), 99.5)), 1e-3
    )
    a = np.clip((src * scale + 128), 0, 255).astype("uint8")
    b = np.clip((dst * scale + 128), 0, 255).astype("uint8")
    k1, d1 = detector.detectAndCompute(a, (mask.astype("uint8") * 255))
    k2, d2 = detector.detectAndCompute(b, (mask.astype("uint8") * 255))
    if d1 is None or d2 is None or len(k1) < 4 or len(k2) < 4:
        return None, {
            "success": False,
            "reason": "too_few_features",
            "features_src": len(k1),
            "features_dst": len(k2),
        }
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(d1, d2, k=2)
    good = [m for m, n in pairs if m.distance < 0.72 * n.distance]
    if len(good) < 4:
        return None, {
            "success": False,
            "reason": "too_few_matches",
            "matches": len(good),
        }
    p = np.float32([k1[m.queryIdx].pt for m in good])
    q = np.float32([k2[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.estimateAffinePartial2D(
        p,
        q,
        method=cv2.RANSAC,
        ransacReprojThreshold=1.5,
        maxIters=3000,
        confidence=0.995,
    )
    if matrix is None:
        return None, {"success": False, "reason": "ransac_failed", "matches": len(good)}
    before, after, overlap = _score(src, dst, mask, matrix)
    ok = (
        inliers is not None
        and int(inliers.sum()) >= 4
        and after is not None
        and before is not None
        and after > before
    )
    if (
        np.linalg.norm(matrix[:, 2]) > 15
        or np.max(np.abs(matrix[:, :2] - np.eye(2))) > 0.08
    ):
        ok = False
    diagnostics = {
        "success": bool(ok),
        "reason": "" if ok else "no_ncc_improvement",
        "matches": len(good),
        "inliers": int(inliers.sum()) if inliers is not None else 0,
        "ncc_before": before,
        "ncc_after": after,
        "overlap_pixels": overlap,
    }
    return (matrix.astype(float) if ok else None), diagnostics


def _dense(src, dst, mask):
    # Estimate destination-to-source flow in the convention used by warp.
    # Farneback expects contrast on an 8-bit scale. Spatially regularize
    # inverse offsets across missing windows without inserting zero vectors.
    def image(x):
        scale = 80 / max(np.percentile(abs(x[mask]), 97), 1e-4)
        return np.clip(x * scale + 128, 0, 255).astype("float32")

    flow = cv2.calcOpticalFlowFarneback(
        image(dst), image(src), None, 0.5, 3, 19, 4, 5, 1.2, 0
    )
    inside = cv2.erode(mask.astype("uint8"), np.ones((7, 7), np.uint8)) > 0
    if inside.sum() < 100:
        return None, {"success": False, "reason": "insufficient_flow_support"}
    center = np.median(flow[inside], axis=0)
    residual = np.clip(flow - center, -0.8, 0.8)
    smooth = lambda a: cv2.GaussianBlur(a, (0, 0), 12)
    weights = smooth(inside.astype("float32"))
    offsets = smooth(residual * inside[..., None]) / (weights[..., None] + 0.15)
    field = cv2.resize(offsets, (9, 9), interpolation=cv2.INTER_AREA) + center
    if (
        np.max(np.abs(field)) > 2.5
        or np.max(np.abs(np.diff(field, axis=0))) > 0.8
        or np.max(np.abs(np.diff(field, axis=1))) > 0.8
    ):
        return None, {
            "success": False,
            "reason": "flow_out_of_bounds",
            "field_max": float(np.max(np.abs(field))),
        }
    matrix = np.eye(2, 3, dtype=float)
    before, after, overlap = _score(src, dst, mask, matrix)
    corrected, corrected_valid = warp(
        src[None], mask, matrix, mask.shape, field.ravel().tolist()
    )
    corrected_score = _ncc(corrected[0], dst, corrected_valid & mask)
    after = _ncc(src, dst, corrected_valid & mask)
    if corrected_score is None or after is None or corrected_score <= after + 1e-5:
        return None, {
            "success": False,
            "reason": "no_ncc_improvement",
            "ncc_before": before,
            "ncc_after": corrected_score,
        }
    return matrix, {
        "success": True,
        "ncc_before": before,
        "ncc_after": corrected_score,
        "overlap_pixels": overlap,
        "field_max": float(np.max(np.abs(field))),
        "field": field.ravel().astype(float).tolist(),
    }


def match(proxy, lr_rgbn, valid, method):
    """Run one experimental matcher without changing either input image."""
    if method not in METHODS:
        raise ValueError(f"unknown geometry method {method!r}; choose from {METHODS}")
    proxy, lr, mask = _check(proxy, lr_rgbn, valid)
    src, dst = _images(proxy, lr, mask)
    if method == "phase":
        matrix, meta = _phase(src, dst, mask)
        return matrix, None, meta
    if method == "ecc_translation":
        matrix, diagnostics = _ecc(src, dst, mask, cv2.MOTION_TRANSLATION)
        return matrix, None, diagnostics
    if method == "ecc_affine":
        matrix, diagnostics = _ecc(src, dst, mask, cv2.MOTION_AFFINE)
        return matrix, None, diagnostics
    if method == "sift_ransac":
        matrix, diagnostics = _sift(src, dst, mask)
        return matrix, None, diagnostics
    matrix, diagnostics = _dense(src, dst, mask)
    field = diagnostics.pop("field", None)
    return matrix, field, diagnostics
