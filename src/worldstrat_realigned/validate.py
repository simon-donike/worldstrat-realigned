"""Integrity checks for a materialised WorldStrat Realigned release.

The validator is deliberately independent of the downloader.  It checks the
portable indexes first, then inspects every raster referenced by the pair
manifest and writes a machine-readable report under ``reports``.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import rasterio

from . import pipeline, quality, source, worldcover
from .manifest import is_slim_release, read_pair_indexes


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_jsonable(x) for x in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if not isinstance(value, (list, tuple, dict)):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
    return value


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _path(release: Path, value: Any) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else release / p


def _read_table(release: Path, stem: str) -> pd.DataFrame:
    for suffix, reader in (
        (".parquet", pd.read_parquet),
        (".jsonl", lambda p: pd.read_json(p, lines=True)),
        (".csv", pd.read_csv),
    ):
        p = release / f"{stem}{suffix}"
        if p.exists():
            return reader(p)
    raise FileNotFoundError(f"missing {stem}.parquet/jsonl/csv under {release}")


def _raster(path: Path, *, landcover=False) -> dict[str, Any]:
    with rasterio.open(path) as src:
        arr = src.read()
        transform = tuple(float(x) for x in src.transform[:6])
        tiled = bool(src.profile.get("tiled", False))
        overviews = src.overviews(1) if src.count else []
        finite = bool(np.isfinite(arr.astype(np.float32, copy=False)).all())
        image_tags = {
            str(k).upper(): str(v).upper()
            for k, v in src.tags(ns="IMAGE_STRUCTURE").items()
        }
        info = {
            "height": int(src.height),
            "width": int(src.width),
            "count": int(src.count),
            "dtype": str(src.dtypes[0]),
            "crs": src.crs.to_string() if src.crs else None,
            "transform": transform,
            "tiled": tiled,
            "compression": str(src.compression) if src.compression else None,
            "overviews": overviews,
            "finite": finite,
            "layout": image_tags.get("LAYOUT"),
            "bounds": tuple(float(x) for x in src.bounds),
            "block_shapes": tuple((int(h), int(w)) for h, w in src.block_shapes),
            "minimum": float(np.nanmin(arr)) if arr.size else None,
            "maximum": float(np.nanmax(arr)) if arr.size else None,
        }
        if landcover:
            info["nodata"] = src.nodata
            if src.count == 1 and arr.dtype == np.uint8:
                info["summary"] = worldcover.summarize(arr[0])
        return info


def _list_value(value: Any) -> list[Any]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
            return (
                _list_value(decoded)
                if isinstance(decoded, (list, tuple, set))
                else [decoded]
            )
        except Exception:
            return [x.strip() for x in value.strip("[]() ").split(",") if x.strip()]
    return [value]


def _same_transform(value: Any, observed: tuple[float, ...]) -> bool:
    vals = _list_value(value)
    try:
        return len(vals) == 6 and bool(
            np.allclose(np.asarray(vals, dtype=float), observed, rtol=0, atol=1e-8)
        )
    except (TypeError, ValueError):
        return False


def _replay_errors(release, rec, cache):
    """Recreate a pair from its manifest, without estimating a new transform."""
    import zipfile

    from . import radiometry, registration

    tile = rec["id"]
    errors = []
    visit = f"lr_dataset/{tile}/L2A/{tile}-{int(rec['n'])}-L2A_data.tiff"
    if rec["source_lr"] != visit:
        errors.append("source_lr_path_mismatch")
    with zipfile.ZipFile(source.cache_path(cache, tile, source.LR)) as archive:
        data = archive.read(visit)
    if hashlib.sha256(data).hexdigest() != rec["source_lr_sha256"]:
        errors.append("source_lr_sha256_mismatch")
    original, _, _ = pipeline.read_tiff(data)
    with rasterio.open(release / rec["lr"]) as lr:
        if not np.array_equal(lr.read(), original, equal_nan=True):
            errors.append("lr_samples_changed")
    if "worldcover" in rec:
        expected_classes, tiles = worldcover.aligned(cache, rec)
        with rasterio.open(release / rec["worldcover"]) as classes:
            if not np.array_equal(classes.read(1), expected_classes):
                errors.append("worldcover_replay_mismatch")
        if tiles != _list_value(rec.get("worldcover_tiles")):
            errors.append("worldcover_tiles_mismatch")
    path = source.cache_path(cache, tile, source.HR)
    if rec["source_hr"] != f"hr_dataset/{tile}/{tile}_ps.tiff":
        errors.append("source_hr_path_mismatch")
    if _hash(path) != rec["source_hr_sha256"]:
        errors.append("source_hr_sha256_mismatch")
    with rasterio.open(path) as raw:
        hr = raw.read().astype("float32")
    valid = np.isfinite(hr).all(axis=0) & np.any(hr != 0, axis=0)
    matrix = np.asarray(rec["warp_matrix"]).reshape(2, 3)
    field = _list_value(rec.get("inverse_field_lr")) or None
    aligned, valid = registration.warp(hr, valid, matrix, original.shape[1:], field)
    calibrated = radiometry.apply(aligned, json.loads(rec["radiometry_json"]))
    valid &= np.isfinite(calibrated).all(axis=0)
    # Version 1.0.1 capped bright samples at 1.0 before storage.
    ceiling = 10000 if rec["version"] == "1.0.1" else 65535
    calibrated[:, ~valid] = 0
    expected = np.rint(np.clip(calibrated * rec["hr_scale"], 0, ceiling)).astype(
        "uint16"
    )
    # Projection runs keep the exact baseline reconstruction above as their
    # starting point, then apply the recorded Sentinel-2 consistency solve.
    # This makes replay independent of the projected raster itself and keeps
    # the original source, registration and radiometry checks intact.
    projection_method = rec.get("projection_method")
    if isinstance(projection_method, str) and projection_method:
        from .projection import project_encoded

        with rasterio.open(release / rec["qa"]) as qa_raster:
            qa = qa_raster.read(1)
        if qa.shape != original.shape[1:]:
            errors.append("projection_qa_grid_mismatch")
        else:
            expected, projection_diagnostics = project_encoded(
                expected,
                valid,
                original[[3, 2, 1, 7]],
                qa,
                method=str(projection_method),
            )
            if not isinstance(expected, np.ndarray) or expected.dtype != np.uint16:
                errors.append("projection_output_dtype_mismatch")
            for key in (
                "projection_steps",
                "projection_pixels",
                "projection_mae_after",
                "projection_sam_after",
            ):
                if key not in rec:
                    continue
                actual, recorded = projection_diagnostics[key], rec[key]
                if pd.isna(actual) and pd.isna(recorded):
                    continue
                if (
                    pd.isna(actual)
                    or pd.isna(recorded)
                    or not np.isclose(recorded, actual, atol=1e-9, rtol=1e-6)
                ):
                    errors.append(f"{key}_mismatch")
    with rasterio.open(release / rec["hr"]) as output:
        if not np.array_equal(output.read(), expected):
            errors.append("hr_replay_mismatch")
        if not np.array_equal(output.dataset_mask() > 0, valid):
            errors.append("hr_validity_mismatch")
    return errors


def _score_matches(row):
    score = row.get("quality_score")
    try:
        if not 0 <= score <= 1:
            return False
        scorer = (
            quality.quality_score
            if "quality_category" in row
            else quality.legacy_quality_score
        )
        expected = scorer(row)
        return abs(score - expected) < 1e-12
    except (ValueError, TypeError):
        return False


def _category_matches(row):
    """Return ``None`` for legacy rows and a boolean for categorized rows."""
    if "quality_category" not in row:
        return None
    try:
        category = quality.quality_category(float(row["quality_score"]))
        return str(row["quality_category"]) == category
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _same_score(left, right) -> bool:
    try:
        return bool(np.isclose(float(left), float(right), rtol=0, atol=1e-12))
    except (TypeError, ValueError):
        return left == right


def _curve_errors(root: Path, release: Path, metadata: pd.DataFrame) -> list[str]:
    """Check each split against its scores. Only legacy curves are optional."""
    candidates = (
        release / "quality-retention.csv",
        root / "reports" / "quality-retention.csv",
    )
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if "quality_category" in metadata and not is_slim_release(release):
        if path != candidates[0] or not (release / "quality-retention.svg").is_file():
            return ["quality_curve_missing"]
    if path is None:
        return []
    try:
        curve = pd.read_csv(path)
    except Exception as exc:
        return [f"quality_curve_unreadable:{type(exc).__name__}"]
    required = {"threshold", "kept"}
    if not required.issubset(curve.columns):
        return ["quality_curve_missing_threshold_or_kept"]
    errors = []
    if "quality_category" in metadata:
        expected_splits = {"all", "train", "val", "test", "unknown"}
        if (
            not {"split", "dropped", "total"}.issubset(curve)
            or set(curve.split) != expected_splits
        ):
            return ["quality_curve_missing_counts"]
        counts = curve[["total", "kept", "dropped"]].apply(
            pd.to_numeric, errors="coerce"
        )
        if (
            counts.isna().any().any()
            or not (counts.kept + counts.dropped).eq(counts.total).all()
        ):
            errors.append("quality_curve_dropped_mismatch")
    groups = (
        curve.groupby("split", sort=False) if "split" in curve else [("all", curve)]
    )
    for split, group in groups:
        threshold = pd.to_numeric(group["threshold"], errors="coerce")
        kept = pd.to_numeric(group["kept"], errors="coerce")
        if threshold.isna().any() or (~threshold.between(0, 1)).any():
            errors.append("quality_curve_invalid_threshold")
        if threshold.duplicated().any() or not threshold.is_monotonic_increasing:
            errors.append("quality_curve_threshold_order")
        if "quality_score" not in metadata:
            continue
        scores = pd.to_numeric(metadata["quality_score"], errors="coerce")
        if split != "all" and "split" in metadata:
            scores = scores[metadata["split"].astype(str) == str(split)]
        if "quality_category" in metadata:
            if (
                threshold.tolist() != [i / 100 for i in range(101)]
                or not group.total.eq(len(scores)).all()
            ):
                errors.append("quality_curve_incomplete")
        expected = threshold.map(
            lambda value: int(scores.ge(value).sum()) if pd.notna(value) else -1
        )
        if not kept.eq(expected).all():
            errors.append("quality_curve_kept_mismatch")
        if "quality_category" in metadata:
            for field, counts in [
                ("kept_fraction", expected),
                ("dropped_fraction", len(scores) - expected),
            ]:
                fractions = (
                    counts / len(scores) if len(scores) else np.zeros(len(group))
                )
                if field not in group or not np.allclose(
                    pd.to_numeric(group[field], errors="coerce"),
                    fractions,
                    rtol=0,
                    atol=5.1e-9,
                ):
                    errors.append("quality_curve_fraction_mismatch")
    return errors


def _policy_errors(metadata: pd.DataFrame, revisits: pd.DataFrame) -> list[str]:
    """Check score/category and current revisit ordering when fields exist."""
    errors: list[str] = []
    categorized = "quality_category" in metadata or "quality_category" in revisits
    if not categorized or not {"id", "n"}.issubset(metadata.columns):
        return errors
    for name, table, needed in (
        ("metadata", metadata, ("quality_category", "selection_reason")),
        ("revisits", revisits, ("quality_category", "selection_rank", "selected")),
    ):
        for column in needed:
            if column not in table:
                errors.append(f"{name}_missing_{column}")
    if errors:
        return errors
    pairs = metadata.set_index("id", drop=False)
    if not {"tile", "n"}.issubset(revisits.columns):
        return errors
    for tile, rows in revisits.groupby("tile", sort=False):
        if tile not in pairs.index:
            continue
        pair = pairs.loc[tile]
        if isinstance(pair, pd.DataFrame):
            pair = pair.iloc[0]
        selected = rows[
            rows["selected"].astype(str).str.lower().isin(("true", "1", "yes"))
        ]
        if len(selected) != 1:
            continue
        chosen = selected.iloc[0]
        if (
            "quality_score" in pair
            and "quality_score" in chosen
            and not _same_score(pair["quality_score"], chosen["quality_score"])
        ):
            errors.append(f"selected_quality_score_mismatch:{tile}")
        if (
            "quality_category" in pair
            and "quality_category" in chosen
            and str(pair["quality_category"]) != str(chosen["quality_category"])
        ):
            errors.append(f"selected_quality_category_mismatch:{tile}")
        if "selection_reason" in pair:
            try:
                expected_reason = pipeline.selection_reason(chosen.to_dict())
            except (AttributeError, KeyError, TypeError, ValueError):
                expected_reason = None
            if expected_reason is not None and str(pair["selection_reason"]) != str(
                expected_reason
            ):
                errors.append(f"selection_reason_mismatch:{tile}")
        if (
            "selection_rank" not in rows
            or "selected" not in rows
            or "quality_score" not in rows
        ):
            continue
        try:
            ranked = sorted(rows.to_dict("records"), key=pipeline.rank)
        except (AttributeError, KeyError, TypeError, ValueError):
            errors.append(f"selection_rank_uncheckable:{tile}")
            continue
        for expected_rank, item in enumerate(ranked, 1):
            try:
                actual_rank = int(item.get("selection_rank"))
            except (TypeError, ValueError):
                actual_rank = None
            if actual_rank != expected_rank:
                errors.append(f"selection_rank_mismatch:{tile}:{item.get('n')}")
            is_selected = str(item.get("selected", False)).lower() in (
                "true",
                "1",
                "yes",
            )
            if is_selected != (expected_rank == 1):
                errors.append(f"selected_rank_mismatch:{tile}:{item.get('n')}")
    return errors


def _check_record(release: Path, row: Mapping[str, Any], cache=None) -> dict[str, Any]:
    rec = dict(row)
    errors: list[str] = []
    warnings: list[str] = []
    assets: dict[str, dict[str, Any]] = {}
    keys = ["lr", "hr", "qa"]
    if "quality_score" in rec or any(k.startswith("worldcover") for k in rec):
        keys.append("worldcover")
        if not _score_matches(rec):
            errors.append("quality_score_mismatch")
        category_matches = _category_matches(rec)
        if category_matches is False:
            errors.append("quality_category_mismatch")
    for key in keys:
        value = rec.get(key)
        if value is None or str(value).lower() in ("", "nan", "none"):
            errors.append(f"missing_{key}")
            continue
        p = _path(release, value)
        if Path(str(value)).is_absolute() or not p.resolve().is_relative_to(
            release.resolve()
        ):
            errors.append(f"{key}_outside_release")
            continue
        if not p.is_file():
            errors.append(f"missing_{key}_file")
            continue
        try:
            assets[key] = _raster(p, landcover=key == "worldcover")
        except Exception as exc:
            errors.append(f"bad_{key}_raster:{type(exc).__name__}")
            continue
        expected = rec.get(f"{key}_sha256")
        if expected is None or str(expected).strip().lower() in ("", "nan", "none"):
            errors.append(f"{key}_sha256_missing")
        elif str(expected).lower() != _hash(p):
            errors.append(f"{key}_sha256_mismatch")
        if not assets[key]["finite"]:
            errors.append(f"{key}_nonfinite")
        if not assets[key]["tiled"]:
            errors.append(f"{key}_not_tiled")
        if assets[key]["layout"] != "COG":
            errors.append(f"{key}_missing_cog_layout")
        if assets[key]["compression"] in (None, "Compression.none"):
            errors.append(f"{key}_not_compressed")
        if any(h <= 0 or w <= 0 for h, w in assets[key]["block_shapes"]):
            errors.append(f"{key}_invalid_blocks")
        # Tiny scenes are valid COGs without overviews.  Larger assets should
        # carry an overview pyramid, as produced by rasterio's COG driver.
        if (
            max(assets[key]["height"], assets[key]["width"]) >= 512
            and not assets[key]["overviews"]
        ):
            errors.append(f"{key}_missing_overviews")
        # Both categorical sidecars share the selected observation's grid.
        grid = "lr" if key in ("qa", "worldcover") else key
        declared_dims = tuple(
            rec.get(f"{key}_{d}", rec.get(f"{grid}_{d}")) for d in ("height", "width")
        )
        if not all(
            x is not None and str(x).lower() not in ("nan", "none", "")
            for x in declared_dims
        ):
            errors.append(f"{key}_dimensions_missing")
        else:
            try:
                if tuple(int(x) for x in declared_dims) != (
                    assets[key]["height"],
                    assets[key]["width"],
                ):
                    errors.append(f"{key}_dimensions_mismatch")
            except (TypeError, ValueError):
                errors.append(f"{key}_dimensions_invalid")
        transform = rec.get(f"{key}_transform", rec.get(f"{grid}_transform"))
        if transform is None:
            errors.append(f"{key}_transform_missing")
        elif not _same_transform(transform, assets[key]["transform"]):
            errors.append(f"{key}_transform_mismatch")
        if rec.get("crs") is None or str(rec.get("crs")) in ("", "nan", "None"):
            errors.append("manifest_crs_missing")
        elif str(rec.get("crs")) != assets[key]["crs"]:
            errors.append(f"{key}_crs_manifest_mismatch")

    if "worldcover" in assets:
        cover = assets["worldcover"]
        if cover["dtype"] != "uint8" or cover["count"] != 1 or cover["nodata"] != 0:
            errors.append("worldcover_invalid_encoding")
        if "lr" in assets and any(
            assets["lr"][key] != cover[key]
            for key in ("height", "width", "transform", "crs")
        ):
            errors.append("worldcover_grid_mismatch")
        if rec.get("worldcover_version") != worldcover.VERSION:
            errors.append("worldcover_version_mismatch")
        for field, expected in cover.get("summary", {}).items():
            actual = _jsonable(rec.get(field))
            if field == "worldcover_percentages_json":
                expected = json.loads(expected)
                try:
                    actual = json.loads(actual)
                except (TypeError, ValueError):
                    actual = None
            if field not in rec or actual != expected:
                errors.append(f"{field}_mismatch")
    if "lr" in assets:
        if assets["lr"]["count"] != 12:
            errors.append("lr_not_12_band")
        if assets["lr"]["dtype"] != "float32":
            errors.append("lr_not_float32")
        if assets["lr"]["minimum"] is not None and (
            assets["lr"]["minimum"] < -0.05 or assets["lr"]["maximum"] > 1.5
        ):
            # L2A inputs are preserved. Bright surfaces can legitimately exceed 1.
            warnings.append("lr_reflectance_out_of_range")
    if "hr" in assets and assets["hr"]["dtype"] != "uint16":
        errors.append("hr_not_uint16")
    if "hr" in assets and assets["hr"]["maximum"] == 65535:
        warnings.append("hr_at_storage_ceiling")
    if "qa" in assets and assets["qa"]["dtype"] != "uint8":
        errors.append("qa_not_uint8")
    if "qa" in assets and (
        assets["qa"]["minimum"] is not None
        and (assets["qa"]["minimum"] < 0 or assets["qa"]["maximum"] > 15)
    ):
        errors.append("qa_bits_out_of_range")
    if "hr" in assets and assets["hr"]["count"] != 4:
        errors.append("hr_not_4_band")
    if {"lr", "hr", "qa"} <= set(assets):
        if assets["qa"]["count"] != 1 or (
            assets["qa"]["height"],
            assets["qa"]["width"],
        ) != (assets["lr"]["height"], assets["lr"]["width"]):
            errors.append("qa_grid_mismatch")
    if {"lr", "hr", "qa"} <= set(assets):
        crss = {assets[k]["crs"] for k in ("lr", "hr", "qa")}
        if (
            not assets["lr"]["crs"]
            or not assets["hr"]["crs"]
            or not assets["qa"]["crs"]
        ):
            errors.append("missing_crs")
        if len(crss) != 1:
            errors.append("crs_mismatch")
        if any(
            not np.allclose(
                assets["lr"]["bounds"], assets[k]["bounds"], rtol=0, atol=1e-7
            )
            for k in ("hr", "qa")
        ):
            errors.append("bounds_mismatch")
        rec_lh, rec_lw = assets["lr"]["height"], assets["lr"]["width"]
        rec_hh, rec_hw = assets["hr"]["height"], assets["hr"]["width"]
        if rec_lh < 2 or rec_lw < 2 or rec_hh < 2 or rec_hw < 2:
            errors.append("invalid_dimensions")
        if rec_hh <= rec_lh or rec_hw <= rec_lw:
            errors.append("hr_not_higher_resolution")
    if cache is not None and not errors:
        try:
            errors.extend(_replay_errors(release, rec, cache))
        except Exception as exc:
            errors.append(f"replay_failed:{type(exc).__name__}:{exc}")
    flags = rec.get("flags", [])
    if isinstance(flags, str):
        try:
            flags = json.loads(flags)
        except Exception:
            flags = [flags]
    quality_pass = rec.get("quality_pass", False)
    if isinstance(quality_pass, str):
        quality_pass = quality_pass.lower() in ("true", "1", "yes")
    return {
        "id": str(rec.get("id", rec.get("tile", ""))),
        "errors": errors,
        "warnings": warnings,
        "assets": assets,
        "quality_pass": bool(quality_pass),
        "flags": flags,
    }


def validate(
    root: str | Path,
    *,
    expected_count: int | None = 3928,
    workers: int = 4,
    replay_cache: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a release and write ``reports/validation.json``.

    ``expected_count`` may be ``None`` for partial pilots.  The function
    returns the report even when content errors are present, and raises only
    for an absent or unreadable manifest.
    """
    root = Path(root)
    replay_cache = Path(replay_cache) if replay_cache is not None else None
    release = root / "release"
    pairs, errors = read_pair_indexes(release)
    metadata = pairs.to_pandas()
    revisits = _read_table(release, "revisits")
    if "id" not in metadata.columns:
        errors.append("metadata_missing_id")
    if "n" not in metadata.columns:
        errors.append("metadata_missing_selected_revisit")
    if metadata.empty:
        errors.append("metadata_empty")
    if metadata.get("id", pd.Series(dtype=str)).astype(str).duplicated().any():
        errors.append("metadata_duplicate_id")
    if expected_count is not None and len(metadata) != expected_count:
        errors.append(f"metadata_count:{len(metadata)}!={expected_count}")
    has_keys = {"tile", "n"}.issubset(revisits.columns)
    if not has_keys:
        errors.append("revisits_missing_tile_or_n")
    if has_keys and not revisits.empty and revisits.duplicated(["tile", "n"]).any():
        errors.append("revisits_duplicate_tile_n")
    if "selected" not in revisits.columns:
        errors.append("revisits_missing_selected")
    elif has_keys and "id" in metadata:
        selected = revisits[
            revisits.selected.astype(str).str.lower().isin(("true", "1", "yes"))
        ]
        if not selected.empty and selected["tile"].value_counts().gt(1).any():
            errors.append("multiple_selected_revisits")
        if set(metadata.id.astype(str)) - set(revisits.tile.astype(str)):
            errors.append("metadata_tiles_missing_revisits")
        index = metadata.set_index("id")["n"].to_dict() if "n" in metadata else {}
        if set(revisits.tile) != set(metadata.id):
            errors.append("revisit_tile_mismatch")
        for tile, rows in revisits.groupby("tile"):
            if tile not in index:
                errors.append(f"unexpected_revisit:{tile}")
                continue
            ns = sorted(
                pd.to_numeric(rows.get("n", pd.Series(dtype=float)), errors="coerce")
                .dropna()
                .astype(int)
                .tolist()
            )
            if ns != list(range(1, 17)):
                errors.append(f"revisits_not_1_to_16:{tile}")
            chosen = rows[
                rows.selected.astype(str).str.lower().isin(("true", "1", "yes"))
            ]
            if len(chosen) != 1:
                errors.append(f"selected_revisit_count:{tile}")
            elif "n" in metadata.columns and int(chosen.iloc[0]["n"]) != int(
                index[tile]
            ):
                errors.append(f"selected_revisit_mismatch:{tile}")
    # Legacy releases lack both extensions. A partially upgraded release is invalid.
    enriched = (
        "quality_score" in metadata
        or "quality_score" in revisits
        or "worldcover" in metadata
    )
    if enriched:
        for frame, name in ((metadata, "metadata"), (revisits, "revisits")):
            for field in ("split", "source_splits", "split_status", "quality_score"):
                if field not in frame:
                    errors.append(f"{name}_missing_{field}")
        for field in ("worldcover", "worldcover_tiles"):
            if field not in metadata:
                errors.append(f"metadata_missing_{field}")
    if {"id", "source_splits"}.issubset(metadata):
        official = None
        if enriched and replay_cache is not None:
            try:
                official = source.split_table(replay_cache)
            except (OSError, KeyError, ValueError):
                errors.append("missing_or_invalid_split_table")
        expected_splits = {}
        for _, row in metadata.iterrows():
            tile = row["id"]
            labels = _list_value(row["source_splits"])
            fields = source.split_fields(
                official[tile] if official is not None else labels
            )
            if not enriched and fields["split_status"] in ("missing", "conflict"):
                # Prior releases used this spelling for ambiguous assignments.
                if row.get("split") == "unassigned":
                    continue
            expected_splits[tile] = fields
            if (
                row.get("split") != fields["split"]
                or labels != fields["source_splits"]
                or row.get("split_status", fields["split_status"])
                != fields["split_status"]
            ):
                errors.append(f"split_mismatch:{tile}")
        if enriched and has_keys:
            for item in revisits.itertuples(index=False):
                fields = expected_splits.get(item.tile)
                if fields and (
                    getattr(item, "split", None) != fields["split"]
                    or getattr(item, "split_status", None) != fields["split_status"]
                    or _list_value(getattr(item, "source_splits", None))
                    != fields["source_splits"]
                ):
                    errors.append(f"revisit_split_mismatch:{item.tile}:{item.n}")
                if not _score_matches(item._asdict()):
                    errors.append(
                        f"revisit_quality_score_mismatch:{item.tile}:{item.n}"
                    )
                if _category_matches(item._asdict()) is False:
                    errors.append(
                        f"revisit_quality_category_mismatch:{item.tile}:{item.n}"
                    )
    errors.extend(_policy_errors(metadata, revisits))
    errors.extend(_curve_errors(root, release, metadata))
    checks: list[dict[str, Any]] = []
    # Each projection replay independently reads and reconstructs the source
    # pair. Separate processes keep the cached projection stencils local.
    projected = replay_cache is not None and "projection_method" in metadata
    executor = ProcessPoolExecutor if projected else ThreadPoolExecutor
    with executor(max_workers=max(1, int(workers))) as pool:
        fs = {
            pool.submit(_check_record, release, row.to_dict(), replay_cache): i
            for i, (_, row) in enumerate(metadata.iterrows())
        }
        for f in as_completed(fs):
            checks.append(f.result())
            if projected and (len(checks) % 250 == 0 or len(checks) == len(fs)):
                print(f"{len(checks)}/{len(fs)} replayed", flush=True)
    checks.sort(key=lambda x: x["id"])
    raster_errors = sum(bool(x["errors"]) for x in checks)
    report = {
        "valid": not errors and raster_errors == 0,
        "errors": errors,
        "n_pairs": int(len(metadata)),
        "source_replay": replay_cache is not None,
        "n_revisits": int(len(revisits)),
        "n_pair_errors": raster_errors,
        "n_quality_pass": int(sum(x["quality_pass"] for x in checks)),
        "pair_checks": checks,
    }
    out = root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.json").write_text(
        json.dumps(_jsonable(report), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


__all__ = ["validate"]
