"""One-time materialisation of observed S2 / corrected SPOT full-scene pairs."""

from __future__ import annotations

import hashlib
import json
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds

from . import masks, radiometry, registration, source

S2 = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B11",
    "B12",
]
COMMON = ["B04", "B03", "B02", "B08"]
MODEL = "cloudsen12-s2-l2a-1.0.0.pt"
VERSION = "1.0.2"
HR_SCALE = 10000


def encode_hr(calibrated, mask):
    """Keep bright observations above 1.0 within the UInt16 storage range."""
    upper = np.iinfo(np.uint16).max / HR_SCALE
    valid = calibrated[:, mask]
    fraction = float(((valid < 0) | (valid > upper)).mean()) if valid.size else None
    scaled = np.where(mask[None], calibrated, 0)
    encoded = np.rint(np.clip(scaled, 0, upper) * HR_SCALE).astype("uint16")
    return encoded, fraction


def output_metrics(raw, raw_valid, encoded, valid, lr, qa):
    """Compare actual stored samples to a raw baseline on common clear support.

    Both reductions use pixel area alone, independently of the fitted response.
    These are descriptive full-scene measurements, including fit regions.
    """
    h, w = qa.shape

    def area(x):
        return cv2.resize(x.astype("float32"), (w, h), interpolation=cv2.INTER_AREA)

    common = (qa == 0) & (area(raw_valid & valid) >= 0.999)
    reference = lr[[3, 2, 1, 7]][:, common].T.astype("float64")
    metrics = {"area_pixels": int(common.sum())}
    for label, image in (("before", raw), ("after", encoded)):
        reduced = np.stack([area(band)[common] for band in image], axis=-1)
        values = radiometry.comparison_metrics(
            reduced.astype("float64") / HR_SCALE, reference
        )
        for key in ("mae", "rmse", "sam_deg"):
            metrics[f"area_{key}_{label}"] = values[key]
    return metrics


def read_tiff(data):
    with MemoryFile(data) as f, f.open() as ds:
        return ds.read(), ds.crs, ds.transform


def quality(row):
    flags = []
    if row["clear_fraction"] < 0.90:
        flags.append("limited_clear_area")
    if abs(row["delta_days"]) > 40:
        flags.append("temporal_gap")
    if not row["registration_reliable"]:
        flags.append("uncertain_registration")
    if not row["spectral_reliable"]:
        flags.append("uncertain_radiometry")
    if row["residual_median_hr"] is None or row["residual_median_hr"] > 1:
        flags.append("median_shift")
    if row["residual_p90_lr"] is None or row["residual_p90_lr"] > 0.5:
        flags.append("local_shift")
    if row["sam_deg"] is None or row["sam_deg"] > 2:
        flags.append("spectral_angle")
    if row.get("model_error"):
        flags.append("cloud_model_error")
    if row.get("date_mismatch"):
        flags.append("date_mismatch")
    # Avoid a knife-edge effect in the flagged pool. Rank by continuous penalties
    # after giving absolute priority to pairs which meet every quality threshold.
    sam = row["sam_deg"] if row["sam_deg"] is not None else 30.0
    res = row["residual_median_lr"] if row["residual_median_lr"] is not None else 2.0
    corr = row["ncc_after"] if row["ncc_after"] is not None else 0.0
    cost = (
        10 * (1 - row["clear_fraction"])
        + min(abs(row["delta_days"]) / 40, 4)
        + min(sam / 4, 4)
        + min(res * 2, 3)
        + 1
        - corr
        + (not row["registration_reliable"])
        + (not row["spectral_reliable"])
        + 5 * bool(row.get("date_mismatch"))
    )
    row.update(flags=flags, quality_pass=not flags, selection_cost=float(cost))


def rank(row):
    return (
        not row["quality_pass"],
        row["selection_cost"],
        abs(row["delta_days"]),
        row["n"],
    )


def evaluate(z, record, hr, valid_hr, proxies, model):
    tile = record["tile"]
    prefix = f"lr_dataset/{tile}/L2A/{tile}-{record['n']}"
    member = prefix + "-L2A_data.tiff"
    data = z.read(member)
    lr, crs, transform = read_tiff(data)
    if lr.shape[0] != 12:
        raise ValueError(f"{member} has {lr.shape[0]} bands")
    lr = lr.astype("float32", copy=False)
    h, w = lr.shape[1:]
    expected = from_bounds(*record["bounds"], w, h)
    if transform.is_identity or not crs:
        transform, crs = expected, rasterio.crs.CRS.from_epsg(4326)
    if crs.to_epsg() != 4326 or not transform.almost_equals(expected, precision=1e-7):
        raise ValueError(f"{member} footprint differs from the WorldStrat index")
    layers = {}
    angles = {}
    for name in (
        "dataMask",
        "CLM",
        "CLP",
        "SCL",
        "sunAzimuthAngles",
        "sunZenithAngles",
        "viewAzimuthMean",
        "viewZenithMean",
    ):
        path = f"{prefix}-{name}.tiff"
        if path not in z.NameToInfo:
            continue
        band = read_tiff(z.read(path))[0][0]
        if name in ("dataMask", "CLM", "CLP", "SCL"):
            layers[name] = band
        else:
            angles[name] = float(np.mean(band))
    qa, mask_metrics = masks.build_mask(lr, layers, model)
    if mask_metrics.get("model_error"):
        raise RuntimeError(mask_metrics["model_error"])
    raw_meta = z.read(prefix + ".metadata").decode("utf-8-sig")
    meta = json.loads(raw_meta)
    mismatch = any(
        str(meta[k])[:10] != record[col]
        for k, col in (
            ("target_date", "highres_date"),
            ("datetime", "lowres_date"),
            ("highres_date", "highres_date"),
            ("lowres_date", "lowres_date"),
        )
        if k in meta
    )
    days = (
        date.fromisoformat(record["lowres_date"])
        - date.fromisoformat(record["highres_date"])
    ).days
    if (h, w) not in proxies:
        proxies[h, w] = registration.prepare_hr(hr, valid_hr, (h, w))
    proxy, support = proxies[h, w]
    rgbn = lr[[3, 2, 1, 7]]
    footprint = cv2.erode((qa == 0).astype("uint8"), np.ones((3, 3), np.uint8)) > 0
    matrix, geo = registration.register(proxy, rgbn, footprint & support)
    warped, inside = registration.warp(
        proxy, support, matrix, (h, w), geo.get("inverse_field_lr")
    )
    warped, geo["extra_blur_sigma_lr"] = registration.match_response(
        warped, rgbn, inside & footprint
    )
    qa[~inside] |= 8
    mapping, spectral = radiometry.fit(warped, rgbn, inside & footprint)
    sx, sy = hr.shape[2] / w, hr.shape[1] / h
    errors = geo.pop("residuals_xy_lr", [])
    residual = (
        float(np.median(np.linalg.norm(np.array(errors) * [sx, sy], axis=1)))
        if errors
        else None
    )
    row = {
        **record,
        **mask_metrics,
        **geo,
        **spectral,
        **angles,
        "source_metadata": raw_meta,
        "source_lr": member,
        "source_lr_sha256": hashlib.sha256(data).hexdigest(),
        "delta_days": days,
        "date_mismatch": mismatch,
        "clear_fraction": float(np.mean(qa == 0)),
        "warp_matrix": matrix.ravel().tolist(),
        "dx_lr": geo["shift_x_lr"],
        "dy_lr": geo["shift_y_lr"],
        "scale_x": sx,
        "scale_y": sy,
        "residual_median_hr": residual,
        "lr_height": h,
        "lr_width": w,
        "lr_transform": list(transform)[:6],
        "crs": crs.to_string(),
    }
    quality(row)
    return row, (lr, qa, transform, matrix, mapping)


def write_cog(path, array, transform, bands, valid=None, scale=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.tif")
    opts = dict(
        driver="COG",
        height=array.shape[1],
        width=array.shape[2],
        count=len(array),
        dtype=array.dtype,
        transform=transform,
        crs="EPSG:4326",
        blocksize=256,
        compress="ZSTD",
        level=6,
        predictor="YES",
        num_threads=1,
        overview_resampling="NEAREST" if len(array) == 1 else "AVERAGE",
    )
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
        rasterio.open(tmp, "w", **opts) as dst,
    ):
        dst.write(array)
        dst.descriptions = tuple(bands)
        dst.scales = (scale,) * len(array)
        if valid is not None:
            dst.write_mask(valid)
    tmp.replace(path)
    return source.digest(path)


def safe(value):
    if isinstance(value, dict):
        return {k: safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def checkpoint(root, tile):
    return root / "cache" / "computed" / (source.key(tile) + ".json")


def compute(root, records, force=False, source_root=None):
    tile = records[0]["tile"]
    cache = (source_root or root) / "cache"
    release = root / "release"
    state = checkpoint(root, tile)
    if state.exists() and not force:
        old = json.loads(state.read_text())["pair"]
        if old.get("version") == VERSION and all(
            (release / old[k]).is_file()
            and source.digest(release / old[k]) == old[k + "_sha256"]
            for k in ("lr", "hr", "qa")
        ):
            return tile
    path = source.cache_path(cache, tile, source.HR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        with rasterio.open(path) as ds:
            hr = ds.read().astype("float32")
            original = list(ds.transform)[:6]
    if hr.shape[0] != 4:
        raise ValueError(f"Expected 4-band SPOT for {tile}")
    valid_hr = np.isfinite(hr).all(axis=0) & np.any(hr != 0, axis=0)
    proxies = {}
    rows = []
    winner = None
    with zipfile.ZipFile(source.cache_path(cache, tile, source.LR)) as archive:
        for record in records:
            row, assets = evaluate(
                archive, record, hr, valid_hr, proxies, cache / MODEL
            )
            rows.append(row)
            if winner is None or rank(row) < rank(winner):
                winner, chosen = row, assets
    for i, r in enumerate(sorted(rows, key=rank)):
        r.update(selected=i == 0, selection_rank=i + 1)
    lr, qa, transform, matrix, mapping = chosen
    h, w = lr.shape[1:]
    hh, hw = hr.shape[1:]
    corrected, mask = registration.warp(
        hr, valid_hr, matrix, (h, w), winner.get("inverse_field_lr")
    )
    calibrated = radiometry.apply(corrected, mapping)
    mask &= np.isfinite(calibrated).all(axis=0)
    quantized, clipped_fraction = encode_hr(calibrated, mask)
    support = cv2.resize(mask.astype("float32"), (w, h), interpolation=cv2.INTER_AREA)
    qa[support < 0.98] |= 8
    ht = from_bounds(*winner["bounds"], hw, hh)
    pair = {
        **winner,
        **output_metrics(hr, valid_hr, quantized, mask, lr, qa),
        "id": tile,
        "version": VERSION,
        "hr_height": hh,
        "hr_width": hw,
        "hr_transform": list(ht)[:6],
        "original_hr_transform": original,
        "source_hr": f"hr_dataset/{tile}/{tile}_ps.tiff",
        "source_hr_sha256": source.digest(path),
        "hr_bands": COMMON,
        "lr_bands": S2,
        "hr_scale": HR_SCALE,
        "hr_valid_fraction": float(mask.mean()),
        "clear_fraction": float(np.mean(qa == 0)),
        "clipped_fraction": clipped_fraction,
        "radiometry_json": json.dumps(mapping, separators=(",", ":"), allow_nan=False),
        "selection_reason": (
            "passed_quality_checks" if winner["quality_pass"] else "best_available"
        ),
        "split_status": (
            "missing"
            if not winner["source_splits"]
            else "conflict" if winner["split"] == "unassigned" else "assigned"
        ),
    }
    # A stricter HR footprint test can only downgrade the final pair.
    if pair["clear_fraction"] < 0.9 and "limited_clear_area" not in pair["flags"]:
        pair["flags"] = pair["flags"] + ["limited_clear_area"]
        pair["quality_pass"] = False
    if not pair["quality_pass"]:
        pair["selection_reason"] = "best_available"
    ident = source.key(tile)
    for k, data, t, names, valid, scale in (
        ("lr", lr, transform, S2, (qa & 1) == 0, 1.0),
        ("hr", quantized, ht, COMMON, mask, 1 / HR_SCALE),
        ("qa", qa[None], transform, ["quality_bits"], None, 1.0),
    ):
        rel = f"{'masks' if k=='qa' else k}/{ident[:2]}/{ident}.tif"
        pair[k] = rel
        pair[k + "_sha256"] = write_cog(release / rel, data, t, names, valid, scale)
    state.parent.mkdir(parents=True, exist_ok=True)
    source.atomic_bytes(
        state,
        json.dumps(safe({"pair": pair, "revisits": rows}), allow_nan=False).encode(),
    )
    return tile


def build(root, limit=None, workers=4, follow=False, force=False, *, source_root=None):
    """Bound CPU/memory, process completed downloads, then publish a consistent index."""
    root = Path(root)
    source_root = Path(source_root or root)
    cache = source_root / "cache"
    scenes = source.catalogue(cache)
    tiles = source.ids(scenes, limit)
    index = root / "release" / "metadata.parquet"
    if index.exists() and limit is not None:
        import pyarrow.parquet as pq

        if pq.read_metadata(index).num_rows > len(tiles):
            raise ValueError(
                "This would shrink a published manifest. Use a new --run name for the subset."
            )
    masks.prepare_model(cache / MODEL, sha256=masks.CLOUDSEN12_MODEL_SHA256)
    pending = set(tiles)
    jobs = {}
    finished = 0
    last_progress = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while pending or jobs:
            for tile in tiles:
                if len(jobs) >= 2 * workers:
                    break
                if tile in pending and all(
                    source.cache_path(cache, tile, a).exists()
                    for a in (source.LR, source.HR)
                ):
                    jobs[
                        pool.submit(compute, root, scenes[tile], force, source_root)
                    ] = tile
                    pending.remove(tile)
            if not jobs:
                if not follow or time.monotonic() - last_progress > 1800:
                    raise RuntimeError(
                        f"Missing sources for {len(pending)} tiles. Resume download first."
                    )
                time.sleep(10)
                continue
            for job in wait(jobs, return_when=FIRST_COMPLETED).done:
                name = jobs.pop(job)
                try:
                    job.result()
                except Exception as exc:
                    raise RuntimeError(f"Error building {name}") from exc
                finished += 1
                last_progress = time.monotonic()
                if finished % 10 == 0 or finished in (1, len(tiles)):
                    print(
                        f"Built {finished}/{len(tiles)} scenes, last {name}", flush=True
                    )
    from .publish import publish

    publish(root, tiles, source_root=source_root)
