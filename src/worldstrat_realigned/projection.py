"""Per-observation back-projection on native, non-integer WorldStrat grids.

The area operator D and scaled transpose follow the unblurred OpenSR-model
spectral correction. We constrain the solution to the valid UInt16 storage
interval at every iteration. Only clear LR observations enter the solve.
"""

from __future__ import annotations

import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import cv2
import numpy as np
import pyarrow.parquet as pq
import rasterio

from . import pipeline, projection_metrics, publish, radiometry, source
from .manifest import full_path

METHODS = ("smooth", "adjoint", "luma")
# Keep the experiment version tied to the baseline policy.  The suffix lets
# manifests distinguish projected assets while publish can still verify which
# baseline pipeline produced them.
VERSION = f"{pipeline.VERSION}+projection.1"
LIMIT = 65535 / pipeline.HR_SCALE
MAX_STEPS = 12
TOLERANCE = 2e-6


@lru_cache(maxsize=128)
def _stencil(high, low):
    """For each HR pixel, find the LR cell(s) it overlaps in one dimension."""
    if not high >= low >= 1:
        raise ValueError("Expected HR dimensions at least as large as LR")
    left, offset = np.divmod(np.arange(high) * low, high)
    spill = offset + low - high
    border = np.flatnonzero(spill > 0)
    return left, border, (spill[border] / low).astype("float32")


def lift(residual, shape):
    """Multiply D.T by the HR/LR pixel count ratio, as in OpenSR's scale².

    In one dimension an HR pixel is either wholly inside an LR footprint
    or shared by two neighbors. Blend only the shared pixels. The separable
    implementation avoids materializing a dense two-dimensional operator.
    """
    ix, bx, wx = _stencil(shape[1], residual.shape[2])
    iy, by, wy = _stencil(shape[0], residual.shape[1])
    horizontal = np.take(residual, ix, axis=2)
    if bx.size:
        col = ix[bx]
        horizontal[:, :, bx] += (residual[:, :, col + 1] - residual[:, :, col]) * wx
    result = np.take(horizontal, iy, axis=1)
    if by.size:
        row = iy[by]
        result[:, by] += (horizontal[:, row + 1] - horizontal[:, row]) * wy[:, None]
    return result


def _luminance_seed(image, target, clear):
    """Transfer local Sentinel-2 chromaticity while retaining SPOT brightness detail."""
    shape = image.shape[1:]
    low = projection_metrics.area(image, clear.shape)
    # Centre chromaticity on the three visible bands. Keep NIR texture separate.
    luma = image[:3].mean(axis=0)
    base = low[:3].mean(axis=0)
    observed = np.where(clear, target[:3], low[:3])

    def up(b):
        return cv2.resize(b, shape[::-1], interpolation=cv2.INTER_CUBIC)

    ratio = (luma + 0.02) / (np.maximum(up(base), 0) + 0.02)
    weight = np.clip(up(clear.astype("float32")), 0, 1)
    image[:3] += weight * (ratio * np.stack([up(b) for b in observed]) - image[:3])


def solve(
    image,
    valid,
    target,
    clear,
    *,
    method="luma",
    max_steps=MAX_STEPS,
    tolerance=TOLERANCE,
):
    """Return a float32 HR image and solver diagnostics. Never modify inputs."""
    if method not in METHODS:
        raise ValueError(f"Unknown projection method {method}")
    x = np.array(image, dtype=np.float32, copy=True)
    y = np.asarray(target, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    clear = np.asarray(clear, dtype=bool)
    if (
        x.ndim != 3
        or y.ndim != 3
        or x.shape[0] != y.shape[0]
        or clear.shape != y.shape[1:]
        or valid.shape != x.shape[1:]
        or min(clear.shape) < 2
        or any(a < b for a, b in zip(valid.shape, clear.shape))
        or (method == "luma" and len(x) < 3)
        or max_steps < 1
        or tolerance < 0
    ):
        raise ValueError("Invalid HR/LR dimensions, mask, or iteration parameters")
    clear = clear & np.isfinite(y).all(axis=0)
    invalid = ~valid
    x[:, invalid] = 0
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite valid HR samples")
    steps = 0
    rmse = None
    clipped = 0
    if clear.any() and valid.any():
        if method == "luma":
            _luminance_seed(x, y, clear)
            x[:, invalid] = 0
        while True:
            residual = np.where(clear, y - projection_metrics.area(x, clear.shape), 0)
            rmse = float(
                np.sqrt(np.sum(residual**2, dtype=float) / (clear.sum() * len(x)))
            )
            if rmse <= tolerance or steps == max_steps:
                break
            if steps == 0 and method != "adjoint":
                # Solve D U c = residual for cubic interpolator U. This avoids
                # introducing a visible rectangular grid into the SPOT detail.
                x += projection_metrics.cubic_residual(residual, valid.shape)
            else:
                x += lift(residual, valid.shape)
            x[:, invalid] = 0
            if steps == 0:
                clipped = np.count_nonzero((x < 0) | (x > LIMIT))
            np.clip(x, 0, LIMIT, out=x)
            steps += 1
    return x, dict(
        method=method,
        steps=steps,
        float_rmse=rmse,
        converged=rmse is not None and rmse <= tolerance,
        initial_clip_fraction=clipped / (valid.sum() * len(x)) if valid.any() else None,
    )


def project_encoded(encoded, valid, lr_rgbn, qa, *, method="luma"):
    """Condition the saved baseline on its observed LR and score after encoding."""
    if encoded.dtype != np.uint16:
        raise ValueError("Expected a UInt16 baseline")
    reference = encoded.astype(np.float32) / pipeline.HR_SCALE
    clear = (qa == 0) & np.isfinite(lr_rgbn).all(axis=0)
    projected, info = solve(reference, valid, lr_rgbn, clear, method=method)
    result, info["clipped_fraction"] = pipeline.encode_hr(projected, valid)
    decoded = result.astype(np.float32) / pipeline.HR_SCALE
    info["pixels"] = int(clear.sum())
    observed = lr_rgbn[:, clear].T.astype("float64")
    for label, image in (("before", reference), ("after", decoded)):
        reduced = projection_metrics.area(image, qa.shape)[:, clear].T.astype("float64")
        metrics = radiometry.comparison_metrics(reduced, observed)
        for key in ("mae", "rmse", "sam"):
            info[f"{key}_{label}"] = metrics["sam_deg" if key == "sam" else key]
        info[f"band_mae_{label}"] = (
            np.abs(reduced - observed).mean(axis=0).tolist() if len(reduced) else None
        )
    info.update(
        projection_metrics.compare_detail(
            projection_metrics.detail(reference, valid),
            projection_metrics.detail(decoded, valid),
        )
    )
    return result, {f"projection_{key}": val for key, val in info.items()}


def _materialize(tile, *, base, root, method):
    """Write an independent, resumable pair. Never update baseline assets."""

    release = root / "release"
    state = pipeline.checkpoint(root, tile)
    prior = pipeline.checkpoint(base, tile)
    parent_digest = source.digest(prior)
    if state.exists():
        saved = json.loads(state.read_text())["pair"]
        if (
            saved.get("baseline_checkpoint_sha256") == parent_digest
            and saved.get("version") == VERSION
            and saved.get("projection_method") == method
            and all(
                (release / saved[k]).is_file()
                and source.digest(release / saved[k]) == saved[k + "_sha256"]
                for k in ("hr", "lr", "qa")
            )
        ):
            return tile
    data = json.loads(prior.read_text())
    pair = data["pair"]
    baseline_version = pair.get("version")
    if pair.get("id") != tile or baseline_version != pipeline.VERSION:
        raise ValueError(
            f"Expected a matching v{pipeline.VERSION} baseline for {tile}, "
            f"got {baseline_version!r}"
        )
    if pair.get("hr_scale") != pipeline.HR_SCALE:
        raise ValueError(
            f"Baseline HR scale mismatch for {tile}: "
            f"expected {pipeline.HR_SCALE}, got {pair.get('hr_scale')!r}"
        )
    for k in ("hr", "lr", "qa"):
        path = base / "release" / pair[k]
        if source.digest(path) != pair[k + "_sha256"]:
            raise ValueError(f"Baseline {k} checksum mismatch for {tile}")
        if k != "hr":
            dest = release / pair[k]
            dest.parent.mkdir(parents=True, exist_ok=True)
            source.atomic_bytes(dest, path.read_bytes())
    with rasterio.open(base / "release" / pair["hr"]) as ds:
        encoded = ds.read()
        valid = ds.dataset_mask() > 0
        transform = ds.transform
    with rasterio.open(release / pair["lr"]) as ds:
        lr = ds.read()
    with rasterio.open(release / pair["qa"]) as ds:
        qa = ds.read(1)
    result, info = project_encoded(encoded, valid, lr[[3, 2, 1, 7]], qa, method=method)
    # Retain exactly the same raw-vs-output diagnostic used by the baseline.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        with rasterio.open(source.cache_path(base / "cache", tile, source.HR)) as ds:
            raw = ds.read().astype("float32")
    raw_valid = np.isfinite(raw).all(axis=0) & np.any(raw != 0, axis=0)
    for k in (
        "hr_sha256",
        "clipped_fraction",
        "area_mae_after",
        "area_sam_deg_after",
        "area_rmse_after",
    ):
        pair["baseline_" + k] = pair[k]
    pair.update(pipeline.output_metrics(raw, raw_valid, result, valid, lr, qa))
    pair.update(
        info,
        version=VERSION,
        baseline_version=baseline_version,
        baseline_checkpoint_sha256=parent_digest,
        clipped_fraction=info["projection_clipped_fraction"],
        projection_max_steps=MAX_STEPS,
        projection_tolerance=TOLERANCE,
        projection_operator="area",
        projection_support="qa == 0",
    )
    pair["hr_sha256"] = pipeline.write_cog(
        release / pair["hr"],
        result,
        transform,
        pipeline.COMMON,
        valid,
        1 / pipeline.HR_SCALE,
    )
    state.parent.mkdir(parents=True, exist_ok=True)
    source.atomic_bytes(
        state, json.dumps(pipeline.safe(data), allow_nan=False).encode()
    )
    return tile


def build(base, root, *, method="luma", workers=4, limit=None):
    """Project a named experiment from the current baseline and all visit records."""

    if base.resolve() == root.resolve() or method not in METHODS:
        raise ValueError(
            "Choose a separate experiment directory and a supported method"
        )
    # The experiment identity covers the source transforms and calibration too.
    metadata = full_path(base / "release")
    tiles = pq.read_table(metadata, columns=["id"]).column("id").to_pylist()[:limit]
    if not tiles or len(set(tiles)) != len(tiles):
        raise ValueError("Expected distinct baseline scenes")
    marker = root / "projection.json"
    config = dict(
        version=VERSION,
        method=method,
        count=len(tiles),
        manifest_sha256=source.digest(metadata),
    )
    if marker.exists():
        if json.loads(marker.read_text()) != config:
            raise ValueError(
                "Different projection settings or baseline. Use a fresh run name."
            )
    elif root.exists() and any(root.iterdir()):
        raise ValueError("Refusing to overwrite an existing experiment")
    root.mkdir(parents=True, exist_ok=True)
    source.atomic_bytes(marker, json.dumps(config).encode())
    worker = partial(_materialize, base=base, root=root, method=method)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=cv2.setNumThreads, initargs=(1,)
    ) as pool:
        for i, tile in enumerate(pool.map(worker, tiles), 1):
            if i == 1 or i % 100 == 0 or i == len(tiles):
                print(f"{i}/{len(tiles)} projected", flush=True)
    print("Writing manifests and checksums", flush=True)
    return publish.publish(root, tiles, source_root=base, workers=workers)
