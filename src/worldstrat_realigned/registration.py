"""Forward SPOT-to-Sentinel registration in LR pixel-centre coordinates."""

from __future__ import annotations

import cv2
import numpy as np


def prepare_hr(hr, hr_valid, lr_shape):
    """Approximate the S2 response with an area integral and a small Gaussian PSF."""
    h, w = lr_shape
    if hr.ndim != 3 or min(h, w) < 2:
        raise ValueError("Expected CHW image and LR (height, width)")
    valid = np.isfinite(hr).all(axis=0)
    if hr_valid is not None:
        valid &= hr_valid

    def reduce(x):
        return cv2.GaussianBlur(
            cv2.resize(x.astype("float32"), (w, h), interpolation=cv2.INTER_AREA),
            (5, 5),
            0.52,
        )

    weight = reduce(valid)
    out = np.stack([reduce(np.where(valid, x, 0)) for x in hr])
    return out / np.maximum(weight, 1e-6), weight > 0.98


def warp(image, valid, matrix, lr_shape, field=None):
    """Apply an LR-space forward affine once, preserving the input dimensions."""
    h, w = image.shape[1:]
    sy, sx = h / lr_shape[0], w / lr_shape[1]
    # OpenCV centres pixel [0,0] at the origin. Match the *edges* of the grids.
    up = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    forward = up[:2] @ np.vstack([matrix, [0, 0, 1]]) @ np.linalg.inv(up)
    if not np.isfinite(forward).all():
        raise ValueError("Non-finite registration")
    if valid is None:
        valid = np.ones((h, w), bool)
    if field is None and np.allclose(forward, np.eye(2, 3), atol=1e-9):
        return image.astype("float32", copy=False), valid.astype(bool, copy=False)
    if field is None:

        def transform(x, interpolation, border):
            return cv2.warpAffine(
                x, forward, (w, h), flags=interpolation, borderMode=border
            )

    else:
        # The correction grid contains inverse displacements at destination
        # locations in LR units, additional to the inverse affine projection.
        yy, xx = np.indices((h, w), dtype="float32")
        inverse = cv2.invertAffineTransform(forward).astype("float32")
        xy = cv2.transform(np.dstack((xx, yy)), inverse)
        extra = cv2.resize(
            np.asarray(field, "float32").reshape(9, 9, 2),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        xy += extra * np.array([sx, sy], dtype="float32")

        def transform(x, interpolation, border):
            return cv2.remap(x, xy, None, interpolation, borderMode=border)

    out = np.stack(
        [
            transform(b.astype("float32"), cv2.INTER_CUBIC, cv2.BORDER_REPLICATE)
            for b in image
        ]
    )
    safe = cv2.erode(valid.astype("uint8"), np.ones((3, 3), np.uint8))
    mask = transform(safe.astype("float32"), cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)
    return out, mask > 0.999


def _feature(x, mask):
    # Standardise bands individually so a single bright NIR band cannot dominate.
    m = x[:, mask]
    mean = m.mean(axis=1)[:, None, None]
    std = m.std(axis=1)[:, None, None]
    y = np.clip((x - mean) / np.maximum(std, 1e-6), -3, 3).mean(axis=0)
    return np.nan_to_num(y).astype("float32")


def _ncc(a, b, mask):
    if mask.sum() < 32:
        return None
    x, y = a[mask].astype(float), b[mask].astype(float)
    x -= x.mean()
    y -= y.mean()
    norm = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / norm) if norm > 1e-10 else None


def _peak(v):
    """Parabolic interpolation of a 3-sample correlation peak."""
    d = v[0] + v[2] - 2 * v[1]
    return float(np.clip(0.5 * (v[0] - v[2]) / d, -0.5, 0.5)) if d < -1e-6 else 0.0


def _points(src, dst, valid, coarse):
    """Find independent local template matches on a regular grid."""
    h, w = src.shape
    dx, dy = np.rint(coarse).astype(int)
    pad = 5
    k = min(12, (min(h, w) - 2 * pad - 4) // 8)
    if k < 5:
        return np.empty((0, 6))
    results = []
    for j, y in enumerate(range(k + pad, h - k - pad + 1, 2 * k)):
        for i, x in enumerate(range(k + pad, w - k - pad + 1, 2 * k)):
            xx, yy = x + dx, y + dy
            r = k + pad
            if yy < r or xx < r or yy + r > h or xx + r > w:
                continue
            template = src[y - k : y + k, x - k : x + k]
            if (
                valid[y - k : y + k, x - k : x + k].mean() < 0.9
                or template.std() < 0.04
            ):
                continue
            c = cv2.matchTemplate(
                dst[yy - r : yy + r, xx - r : xx + r], template, cv2.TM_CCOEFF_NORMED
            )
            _, score, _, (u, v) = cv2.minMaxLoc(c)
            if score < 0.48 or not (0 < u < 2 * pad and 0 < v < 2 * pad):
                continue
            tx, ty = xx + u - pad, yy + v - pad
            if valid[ty - k : ty + k, tx - k : tx + k].mean() < 0.95:
                continue
            subx = _peak(c[v, u - 1 : u + 2])
            suby = _peak(c[v - 1 : v + 2, u])
            results.append(
                (x - 0.5, y - 0.5, tx - x + subx, ty - y + suby, score, (i + j) % 2)
            )
    return np.array(results).reshape(-1, 6)


def _errors(matrix, points):
    return points[:, :2] @ (matrix[:, :2] - np.eye(2)).T + matrix[:, 2] - points[:, 2:4]


def _smooth_local(matrix, train, check, shape):
    """Fit regularized local displacements. Reject unstable or unhelpful fields."""
    if len(train) < 9 or len(check) < 6:
        return None
    h, w = shape
    inverse = cv2.invertAffineTransform(matrix)
    observed = train[:, :2] + train[:, 2:4]
    delta = train[:, :2] - observed @ inverse[:, :2].T - inverse[:, 2]
    inside = np.linalg.norm(delta, axis=1) < 1.25
    if inside.sum() < 9:
        return None
    y, x = np.indices((9, 9), dtype=float)
    grid = np.stack([(x + 0.5) * w / 9 - 0.5, (y + 0.5) * h / 9 - 0.5], axis=2).reshape(
        -1, 2
    )
    d2 = ((grid[:, None, :] - observed[None, inside, :]) ** 2).sum(axis=2)
    weights = np.exp(-d2 / (2 * 25**2)) * train[inside, 4] ** 2
    field = (
        (weights @ delta[inside]) / (weights.sum(axis=1, keepdims=True) + 0.35)
    ).reshape(9, 9, 2)
    # Bound displacement gradients to avoid implausible stretching.
    if max(np.abs(np.diff(field, axis=ax)).max() for ax in (0, 1)) > 0.5:
        return None
    old = np.percentile(np.linalg.norm(_errors(matrix, check), axis=1), [50, 90])
    new = np.percentile(
        np.linalg.norm(_local_errors(matrix, check, field, shape), axis=1), [50, 90]
    )
    if new[0] + 0.01 < 0.90 * old[0] and new[1] < old[1]:
        return field.ravel().tolist()
    return None


def _local_errors(matrix, points, field, shape):
    residual = _errors(matrix, points)
    if field is None:
        return residual
    h, w = shape
    dest = points[:, :2] + points[:, 2:4]
    coords = ((dest + 0.5) * [9 / w, 9 / h] - 0.5).astype("float32")
    offsets = cv2.remap(
        np.array(field).reshape(9, 9, 2),
        coords[:, None, :],
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )[:, 0]
    return residual - offsets @ matrix[:, :2].T


def match_response(proxy, lr, mask):
    """Select additional blur for each band using only radiometry fitting blocks."""
    yy, xx = np.indices(mask.shape)
    fit = mask & ((((yy // 16) * 73856093) ^ ((xx // 16) * 19349663)) % 10 < 6)
    fit = cv2.erode(fit.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
    chosen, sigmas = [], []
    for x, y in zip(proxy, lr):
        best = -2.0
        image = x
        blur = 0.0
        for sigma in (0.0, 0.4, 0.6, 0.8, 1.0, 1.3):
            candidate = cv2.GaussianBlur(x, (0, 0), sigma) if sigma else x
            corr = _ncc(candidate, y, fit)
            if corr is not None and corr > best + 0.0001:
                image, blur, best = candidate, sigma, corr
        chosen.append(image)
        sigmas.append(blur)
    return np.stack(chosen), sigmas


def register(proxy, lr_rgbn, valid, *, detailed=True):
    """Estimate translation then test a bounded affine on unused control points.

    Independent local displacements measure the residual in LR pixels. The
    phase-correlation response is only a peak score, never a distance.
    """
    if proxy.shape != lr_rgbn.shape or proxy.ndim != 3:
        raise ValueError("Expected equal CHW proxy and LR RGBN shapes")
    mask = np.isfinite(proxy).all(0) & np.isfinite(lr_rgbn).all(0)
    if valid is not None:
        mask &= valid
    identity = np.eye(2, 3)
    metrics = dict(
        registration_reliable=False,
        residual_median_lr=None,
        residual_p90_lr=None,
        ncc_before=None,
        ncc_after=None,
        phase_response=None,
        control_points=0,
        check_points=0,
        registration_method="bounds",
        shift_x_lr=0.0,
        shift_y_lr=0.0,
    )
    if mask.sum() < 256 or min(mask.shape) < 24:
        return identity, metrics
    a, b = _feature(proxy, mask), _feature(lr_rgbn, mask)
    initial = _ncc(a, b, mask)
    metrics.update(ncc_before=initial, ncc_after=initial)
    if initial is None:
        return identity, metrics
    h, w = mask.shape
    # Zero-mean high-pass images reduce sensitivity to radiometric bias.
    src = a - cv2.GaussianBlur(a, (0, 0), 2.5)
    dst = b - cv2.GaussianBlur(b, (0, 0), 2.5)
    window = cv2.createHanningWindow((w, h), cv2.CV_32F) * cv2.GaussianBlur(
        mask.astype("float32"), (5, 5), 1
    )
    shift, response = cv2.phaseCorrelate(src * window, dst * window)
    if not np.isfinite(response) or not np.isfinite(shift).all():
        return identity, metrics
    metrics.update(
        phase_response=float(response),
        phase_dx=float(shift[0]),
        phase_dy=float(shift[1]),
    )
    if np.linalg.norm(shift) > 15 or response < 0.035:
        shift = (0.0, 0.0)
    pts = _points(src, dst, mask, shift)
    train = pts[pts[:, 5] == 0]
    check = pts[pts[:, 5] == 1]
    metrics.update(control_points=len(train), check_points=len(check))
    matrix = identity.copy()
    method = "bounds"
    if len(train) >= 3:
        center = np.median(train[:, 2:4], axis=0)
        dist = np.linalg.norm(train[:, 2:4] - center, axis=1)
        good = train[dist < max(0.4, min(2.0, 3 * np.median(dist)))]
        if len(good) >= 3:
            matrix[:, 2] = np.average(good[:, 2:4], axis=0, weights=good[:, 4] ** 2)
            method = "translation"
            metrics["control_inliers"] = len(good)
            if detailed and len(good) >= 7 and len(check) >= 5:
                # Consensus-filtered least squares. Penalise scale/shear and require
                # lower median AND upper-tail errors away from the fitting windows.
                p = np.column_stack([good[:, :2], np.ones(len(good))])
                slope, _, rank, _ = np.linalg.lstsq(p, good[:, 2:4], rcond=None)
                candidate = identity + slope.T
                if rank == 3 and np.linalg.norm(slope[:2]) < 0.025:
                    est = np.percentile(
                        np.linalg.norm(_errors(matrix, check), axis=1), [50, 90]
                    )
                    alt = np.percentile(
                        np.linalg.norm(_errors(candidate, check), axis=1), [50, 90]
                    )
                    if alt[0] + 0.025 < est[0] * 0.90 and alt[1] < est[1]:
                        matrix = candidate
                        method = "affine"
    if method == "bounds" and response > 0.15 and np.linalg.norm(shift) > 0:
        matrix[:, 2] = shift
        method = "phase_only"

    def score(m):
        shifted = cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_CUBIC)
        overlap = mask & (
            cv2.warpAffine(mask.astype("uint8"), m, (w, h), flags=cv2.INTER_NEAREST) > 0
        )
        return _ncc(a, b, overlap), _ncc(shifted, b, overlap)

    before, after = score(matrix)
    if after is None or before is None or after < before or after < 0.15:
        matrix, method = identity, "bounds"
        before = after = initial
    field = None
    if detailed and method in ("translation", "affine"):
        grid = _smooth_local(matrix, train, check, mask.shape)
        if grid is not None:
            local, overlap = warp(a[None], mask, matrix, mask.shape, grid)
            local_score = _ncc(local[0], b, overlap & mask)
            if local_score is not None and local_score > after + 0.0005:
                method = "local"
                field = grid
                before, after = _ncc(a, b, overlap & mask), local_score
    metrics["inverse_field_lr"] = field
    d = (matrix - identity) @ np.array([(w - 1) / 2, (h - 1) / 2, 1.0])
    if field is not None:
        d -= matrix[:, :2] @ np.asarray(field).reshape(9, 9, 2)[4, 4]
    metrics.update(
        registration_method=method,
        ncc_before=before,
        ncc_after=after,
        shift_x_lr=float(d[0]),
        shift_y_lr=float(d[1]),
    )
    if len(check) >= 3:
        residual = _local_errors(matrix, check, field, mask.shape)
        norms = np.linalg.norm(residual, axis=1)
        median, p90 = np.percentile(norms, [50, 90])
        metrics.update(
            residual_median_lr=float(median),
            residual_p90_lr=float(p90),
            residuals_xy_lr=residual.tolist(),
            residual_initial_lr=float(np.median(np.linalg.norm(check[:, 2:4], axis=1))),
            registration_reliable=bool(
                len(train) >= 3
                and after is not None
                and after > 0.35
                and median < 0.6
                and p90 < 1.5
                and np.linalg.norm(d) < 15
            ),
        )
    return matrix, metrics
