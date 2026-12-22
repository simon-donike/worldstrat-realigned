"""Generate compact, reproducible visual assets for the project website.

The site deliberately consumes only local WebP files and a small JSON index.
This module keeps display processing separate from the scientific rasters and
never writes a modified raster back into the dataset release.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd
import rasterio
from PIL import Image

from worldstrat_realigned.manifest import full_path
from worldstrat_realigned.quality import CATEGORY_MINIMUMS
from worldstrat_realigned.retention import retention_payload
from worldstrat_realigned.registration import warp
from worldstrat_realigned.source import HR, cache_path

# Shared categorical palette for the explorer and the manifest figure.
COVER_COLORS = {
    0: "#888c88",
    10: "#17553c",
    20: "#d58838",
    30: "#b1ce61",
    40: "#f6d673",
    50: "#d24d3c",
    60: "#c5ad94",
    70: "#e7f2ff",
    80: "#244a85",
    90: "#62c7b6",
    95: "#108276",
    100: "#9d81b0",
}


def cover_image(classes: np.ndarray) -> Image.Image:
    """Color the categorical raster without interpolation."""
    image = Image.fromarray(classes)
    palette = [0] * 768
    for code, color in COVER_COLORS.items():
        palette[3 * code : 3 * code + 3] = bytes.fromhex(color[1:])
    image.putpalette(palette)
    return image


def _cover_preview(root, row, output):
    if not row.get("worldcover") or not row.get("worldcover_percentages_json"):
        return None
    from worldstrat_realigned.worldcover import CLASSES

    path = _find_path(root / "release", row, "worldcover") or _find_path(
        root, row, "worldcover"
    )
    if path:
        cover_image(_read(path)[0]).save(output)
    shares = json.loads(row["worldcover_percentages_json"])
    return {
        "map": path is not None,
        "valid": _metric(row, "worldcover_valid_fraction"),
        "majority": row.get("worldcover_majority_name"),
        "classes": [
            [int(code), CLASSES[int(code)], value, COVER_COLORS[int(code)]]
            for code, value in sorted(shares.items(), key=lambda item: -item[1])
            if value > 0
        ],
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _as_path(root: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def _find_path(root: Path, rec: dict[str, Any], name: str) -> Path | None:
    value = rec.get(name)
    if value not in (None, "", "nan"):
        path = _as_path(root, value)
        if path.exists():
            return path
    return None


def _square(array: np.ndarray, size: int) -> np.ndarray:
    """Center-crop an HWC array to a square and resize with area filtering."""
    h, w = array.shape[:2]
    side = min(h, w)
    y, x = (h - side) // 2, (w - side) // 2
    crop = array[y : y + side, x : x + side]
    if side == size:
        return crop
    return cv2.resize(
        crop,
        (size, size),
        interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC,
    )


def _stretch(
    chw: np.ndarray, lo: float | None = None, hi: float | None = None
) -> np.ndarray:
    """RGB display conversion with one shared robust scene stretch."""
    rgb = np.asarray(chw, dtype=np.float32)[:3]
    if lo is None or hi is None:
        finite = rgb[np.isfinite(rgb)]
        if finite.size == 0:
            lo, hi = 0.0, 1.0
        else:
            lo, hi = np.percentile(finite, [1.0, 99.0]).tolist()
    # Cubic interpolation of a constant band can leave tiny float32
    # differences. Stretching them to full contrast creates false edges.
    if not math.isfinite(float(hi)) or hi - lo < 1e-6:
        hi = lo + 1.0
    out = np.clip((rgb - float(lo)) / (float(hi) - float(lo)), 0.0, 1.0)
    # A gentle display gamma keeps vegetation and built-up areas legible.
    out = np.power(out, 0.82)
    return np.moveaxis(out, 0, -1)


def _save(array: np.ndarray, path: Path, size: int = 900, quality: int = 88) -> None:
    image = (_square(np.clip(array, 0.0, 1.0), size) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(image).save(path, format="WEBP", quality=quality, method=6)


def _gray(chw: np.ndarray) -> np.ndarray:
    x = np.asarray(chw, dtype=np.float32)[:3]
    if x.shape[0] == 0:
        return np.zeros(x.shape[1:], np.float32)
    return np.tensordot(
        np.array([0.299, 0.587, 0.114], np.float32)[: x.shape[0]], x, axes=(0, 0)
    )


def _registration_edges(lr_display: np.ndarray, size: int) -> np.ndarray:
    """Keep the same Sentinel-2 visible-band contours on both composites."""
    lrgray = _gray(lr_display)
    edge = cv2.Canny(
        np.uint8(np.clip(_stretch(np.stack([lrgray] * 3))[:, :, 0] * 255, 0, 255)),
        45,
        115,
    )
    return _square(cv2.GaussianBlur(edge, (3, 3), 0), size) > 32


def _save_composites(
    directory: Path,
    stem: str,
    views: dict[str, np.ndarray],
    valid: np.ndarray,
    size: int,
) -> bool:
    """Render the same RGBN grids in natural color and NIR/red/green."""
    edges = _registration_edges(views["lr"], size)
    thumbnail = "projected" if "projected" in views else "after"
    composites = {"": [0, 1, 2]}
    has_nir = all(image.shape[0] >= 4 for image in views.values())
    if has_nir:
        composites["-nir"] = [3, 0, 1]
    for suffix, bands in composites.items():
        # One stretch per scene and composite, shared by both sensors and
        # every processing stage. Exclude duplicate grids from the estimate.
        values = np.concatenate(
            [
                image[band, valid]
                for key, image in views.items()
                if key in ("before", "after", "lr", "projected")
                for band in bands
            ]
        )
        values = values[np.isfinite(values)]
        lo, hi = np.percentile(values, [0.8, 99.6]) if values.size else (0.0, 1.0)
        for key, image in views.items():
            display = _stretch(image[bands], lo, hi)
            if key in ("initial", "registered"):
                display = _square(display, size)
                display[edges] = (1.0, 0.29, 0.04)
            _save(display, directory / f"{stem}-{key}{suffix}.webp", size, 86)
            if key == thumbnail:
                _save(display, directory / f"{stem}-thumb{suffix}.webp", 240, 81)
    return has_nir


def _record_paths(root: Path, rec: dict[str, Any]) -> tuple[Path, Path, Path | None]:
    release = root / "release"
    hr = _find_path(release, rec, "hr") or _find_path(root, rec, "hr")
    lr = _find_path(release, rec, "lr") or _find_path(root, rec, "lr")
    qa = _find_path(release, rec, "qa") or _find_path(root, rec, "qa")
    if hr is None or lr is None:
        raise FileNotFoundError(
            f"manifest row has no readable hr/lr paths: {rec.get('id')}"
        )
    return hr, lr, qa


def _manifest(root: Path) -> list[dict[str, Any]]:
    """Read a release manifest from an experiment root."""
    for candidate in (
        full_path(root / "release"),
        root / "release" / "metadata.csv",
        full_path(root),
        root / "metadata.csv",
    ):
        if candidate.exists():
            table = (
                pd.read_parquet(candidate)
                if candidate.suffix == ".parquet"
                else pd.read_csv(candidate)
            )
            return [
                {str(k): _jsonable(v) for k, v in row.items()}
                for row in table.to_dict(orient="records")
            ]
    raise FileNotFoundError(f"No release metadata found under {root}")


def _projection_records(
    root: Path, baseline: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Load and validate a projected release against every baseline asset.

    A projection is an experiment layered over the immutable baseline.  The
    ID set and the baseline HR digest are checked before any preview is read,
    which prevents silently comparing different visits or stale outputs.
    """
    projected = _manifest(root)
    base_by_id = {str(r.get("id", r.get("tile"))): r for r in baseline}
    proj_by_id = {str(r.get("id", r.get("tile"))): r for r in projected}
    if len(base_by_id) != len(baseline) or len(proj_by_id) != len(projected):
        raise ValueError("Duplicate scene IDs in exhibit manifests")
    if set(base_by_id) != set(proj_by_id):
        missing = sorted(set(base_by_id) - set(proj_by_id))[:8]
        extra = sorted(set(proj_by_id) - set(base_by_id))[:8]
        raise ValueError(
            f"Projection manifest does not match baseline IDs, missing={missing}, extra={extra}"
        )
    for scene_id, row in proj_by_id.items():
        expected = base_by_id[scene_id].get("hr_sha256")
        observed = row.get("baseline_hr_sha256")
        if not expected or str(observed) != str(expected):
            raise ValueError(
                f"Projection {scene_id} was generated from a different baseline HR digest"
            )
        for key in ("lr_sha256", "qa_sha256"):
            if base_by_id[scene_id].get(key) != row.get(key):
                raise ValueError(f"Projection {scene_id} changed {key}")
        try:
            _record_paths(root, row)
        except FileNotFoundError as exc:
            raise ValueError(f"Projection is incomplete for {scene_id}") from exc
    return proj_by_id


def _raw_hr(root: Path, scene_id: str) -> np.ndarray:
    path = cache_path(root / "cache", scene_id, HR)
    if not path.exists():
        raise FileNotFoundError(
            f"raw SPOT HR is required for website comparisons: {path}"
        )
    return _read(path)


def _metric(row: dict[str, Any], *names: str) -> float | None:
    for name in names:
        value = row.get(name)
        try:
            value = float(value)
            if math.isfinite(value):
                return value
        except (TypeError, ValueError):
            pass
    return None


# The first four examples span the original urban settlement categories.
# Captions point to landmarks that are visible in both composites.
SHOWCASE = {
    "Landcover-771274": (
        "Urban district",
        "Find the oval track near the top and the two bright roofs beside the rail lines on the right.",
    ),
    "Landcover-771889": (
        "Suburb",
        "Trace the curved road along the edge of the grassland. Look for the small roofs and gardens to its right.",
    ),
    "Landcover-771485": (
        "Town edge",
        "Follow the diagonal road where closely spaced roofs give way to open ground.",
    ),
    "Landcover-770179": (
        "Snowy city",
        "Follow the street grid between the broad rail corridor on the left and the winding river on the right.",
    ),
    "Landcover-1568936": (
        "Forest",
        "Compare the straight edges of the clearings with the uneven texture of the surrounding canopy.",
    ),
    "Landcover-750496": (
        "Wetland",
        "Trace the channel between the dark pools and the ridges of vegetation.",
    ),
    "Landcover-730059": (
        "Farmland",
        "Follow the road across the lower half of the fields. Look for the narrow tracks that meet it.",
    ),
    "Landcover-1210235": (
        "Ice field",
        "Find the dark fractures near the center. The fine streaks in the ice are easiest to see on the right.",
    ),
}

# Vertical object-position percentages for wide screens. The two sides of
# the divider, both composites and the thumbnail share a single framing.
FOCUS_Y = {"Landcover-771274": 16, "Landcover-771889": 84, "Landcover-771485": 62}


def _showcase_candidate(row):
    """Check baseline quality before using a scene as a public highlight."""
    return (
        row.get("source") == "Landcover"
        and row.get("split") == "train"
        and row.get("quality_pass") is True
        and not row.get("cross_split_overlap")
        and (_metric(row, "clear_fraction") or 0) >= 0.92
        and (gap := _metric(row, "delta_days")) is not None
        and abs(gap) <= 1
        and (after := _metric(row, "residual_median_lr")) is not None
        and after < 0.15
        and after < (_metric(row, "residual_initial_lr") or 0)
    )


def _choose(
    rows: list[dict[str, Any]], scene_ids: Iterable[str] | None
) -> list[dict[str, Any]]:
    if scene_ids is not None:
        wanted = list(scene_ids)
        by_id = {str(r.get("id", r.get("tile"))): r for r in rows}
        missing = [x for x in wanted if x not in by_id]
        if missing:
            raise ValueError(f"Unknown scene IDs: {missing}")
        return [by_id[x] for x in wanted]
    # The complete build has a fixed order so site regeneration cannot swap
    # a showcase scene for a flagged or held-out tile. Keep small local
    # pilots useful even when they contain few eligible examples.
    by_id = {r["id"]: r for r in rows if r.get("id") and _showcase_candidate(r)}
    reviewed = [by_id[key] for key in SHOWCASE if key in by_id]
    if len(reviewed) == len(SHOWCASE):
        return reviewed
    candidates = sorted(
        by_id.values(), key=lambda r: (float(r["residual_median_lr"]), r["id"])
    )
    if not candidates:
        candidates = [
            r for r in rows if str(r.get("source", "")).lower() == "landcover"
        ]
        candidates.sort(key=lambda r: (not r.get("quality_pass"), r["id"]))
    selected = list(reviewed)
    seen = {r["id"] for r in selected}
    classes = {r.get("IPCC Class") for r in selected}
    for unique in (True, False):
        for row in candidates:
            category = row.get("IPCC Class")
            if row["id"] in seen or (unique and category in classes):
                continue
            selected.append(row)
            seen.add(row["id"])
            classes.add(category)
            if len(selected) == len(SHOWCASE):
                return selected
    return selected


def _matrix(row: dict[str, Any]) -> np.ndarray:
    value = row.get("warp_matrix")
    if value in (None, "", "nan"):
        raise ValueError(f"manifest row {row.get('id')} has no warp_matrix")
    if isinstance(value, str):
        value = json.loads(value)
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 6:
        arr = arr.reshape(2, 3)
    if arr.shape != (2, 3) or not np.isfinite(arr).all():
        raise ValueError(f"manifest row {row.get('id')} has an invalid warp_matrix")
    return arr


def _footprint(matrix, field, shape):
    """Project the SPOT pixel edges through the registered sampling map.

    Coordinates are normalized to the whole, north-up Sentinel-2 grid. A
    local field lives at destination points. For a fixed source boundary p,
    solve q = A (p - field(q)) + b by fixed-point iteration. Registration
    bounds the local slope to a small fraction of a pixel per pixel.
    """
    h, w = shape
    size = np.array([w, h], dtype=float)
    t = np.linspace(0, 1, 37)[:-1] if field is not None else np.array([0.0])
    zeros = np.zeros_like(t)
    outline = np.concatenate(
        [
            np.column_stack((t, zeros)),
            np.column_stack((zeros + 1, t)),
            np.column_stack((1 - t, zeros + 1)),
            np.column_stack((zeros, 1 - t)),
        ]
    )
    points = outline * size - 0.5
    linear, offset = matrix[:, :2], matrix[:, 2]
    moved = points @ linear.T + offset
    center = (size - 1) / 2
    delta = linear @ center + offset - center
    if field is not None:
        grid = np.asarray(field, dtype=float).reshape(9, 9, 2)
        delta -= linear @ grid[4, 4]
        for _ in range(10):
            uv = np.clip((moved + 0.5) * 9 / size - 0.5, 0, 8)
            start = np.minimum(uv.astype(int), 7)
            x, y = start.T
            a, b = (uv - start).T[:, :, None]
            correction = ((1 - a) * grid[y, x] + a * grid[y, x + 1]) * (1 - b) + (
                (1 - a) * grid[y + 1, x] + a * grid[y + 1, x + 1]
            ) * b
            moved = (points - correction) @ linear.T + offset
    return dict(
        width=w,
        height=h,
        dx=float(delta[0]),
        dy=float(delta[1]),
        outline=np.round((moved + 0.5) / size, 7).tolist(),
    )


def generate(
    root: str | Path,
    output: str | Path,
    scene_ids: Iterable[str] | None = None,
    size: int = 900,
    *,
    source_root: str | Path | None = None,
    benchmarks: bool = False,
    projection_root: str | Path | None = None,
) -> dict[str, Any]:
    """Create website WebPs and a self-contained ``data.js`` index.

    The JavaScript assignment keeps the exhibit usable when opened directly
    from a local checkout, where browsers block ``fetch()`` from ``file://``
    pages.  It remains valid as a normal static asset on GitHub Pages.
    """
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    image_dir = output / "images"
    image_dir.mkdir(exist_ok=True)
    rows = _manifest(root)
    chosen = _choose(rows, scene_ids)
    if not chosen:
        raise ValueError("No matching scenes available for the exhibit")
    projection_by_id = (
        _projection_records(Path(projection_root), rows)
        if projection_root is not None
        else None
    )
    scenes: list[dict[str, Any]] = []
    for index, row0 in enumerate(chosen):
        row = {str(k): _jsonable(v) for k, v in row0.items()}
        scene_id = str(row.get("id", row.get("tile", f"scene-{index:02d}")))
        hr_path, lr_path, qa_path = _record_paths(root, row)
        hr = _raw_hr(Path(source_root or root), scene_id).astype(np.float32)
        lr = _read(lr_path).astype(np.float32)
        if lr.shape[0] >= 12:
            lr_rgbn = lr[[3, 2, 1, 7]]
        else:
            lr_rgbn = lr[:4]
        if not np.isfinite(hr).any():
            raise ValueError(f"raw HR for {scene_id} contains no finite pixels")
        raw = hr / 10000.0
        matrix = _matrix(row)
        registered, valid = warp(
            raw,
            np.any(hr != 0, axis=0),
            matrix,
            lr.shape[1:],
            row.get("inverse_field_lr"),
        )
        calibrated = _read(hr_path).astype("float32") / 10000
        registered[:, ~valid] = 0.0
        projected = None
        projection_row = None
        projection_stats: dict[str, Any] = {}
        if projection_by_id is not None:
            projection_row = projection_by_id[scene_id]
            projected_path, projected_lr_path, projected_qa_path = _record_paths(
                Path(projection_root), projection_row
            )
            projected = _read(projected_path).astype("float32") / 10000.0
            if projected.shape != calibrated.shape:
                raise ValueError(
                    f"Projection {scene_id} has shape {projected.shape}, expected {calibrated.shape}"
                )
            if (
                qa_path is None
                or projected_qa_path is None
                or not np.array_equal(_read(qa_path), _read(projected_qa_path))
            ):
                raise ValueError(f"Projection {scene_id} changed the QA mask")
            # The projection must use the same LR input. This catches accidental
            # experiments that changed the Sentinel-2 source as part of fitting.
            if projected_lr_path.resolve() != lr_path.resolve():
                if not np.array_equal(_read(projected_lr_path), lr, equal_nan=True):
                    raise ValueError(
                        f"Projection {scene_id} does not retain the baseline LR input"
                    )
            projection_stats = projection_row

        def display_grid(bands):
            return np.stack(
                [
                    cv2.resize(
                        band,
                        (raw.shape[2], raw.shape[1]),
                        interpolation=cv2.INTER_CUBIC,
                    )
                    for band in bands
                ]
            )

        # Compare actual stored baseline pixels on the observation grid. Using
        # the projected target here would mostly display the solver constraint.
        spot_lr = np.stack(
            [
                cv2.resize(
                    band, (lr.shape[2], lr.shape[1]), interpolation=cv2.INTER_AREA
                )
                for band in calibrated
            ]
        )
        stem = f"{index:02d}"
        views = {
            "lr": display_grid(lr_rgbn),
            "matched": display_grid(spot_lr),
            "initial": raw,
            "registered": registered,
            "before": registered,
            "after": calibrated,
        }
        if projected is not None:
            views["projected"] = projected
        has_nir = _save_composites(image_dir, stem, views, valid, size)
        scene_payload = {
            "id": scene_id,
            "hasNir": has_nir,
            "settlement": row.get("SMOD Class"),
            "focusY": FOCUS_Y.get(scene_id, 50),
            "label": str(row.get("IPCC Class", row.get("label", "Scene"))),
            "lat": _metric(row, "lat"),
            "lon": _metric(row, "lon"),
            "hrDate": row.get("highres_date", row.get("hr_date")),
            "lrDate": row.get("lowres_date", row.get("lr_date")),
            "shift": _hypot(_metric(row, "dx_lr"), _metric(row, "dy_lr")),
            "footprint": _footprint(matrix, row.get("inverse_field_lr"), lr.shape[1:]),
            "residualBefore": _metric(row, "residual_initial_lr"),
            "residual": _metric(row, "residual_median_lr"),
            "passed": bool(row.get("quality_pass", False)),
            "flags": row.get("flags", []),
            "samBefore": _metric(row, "sam_before_deg", "sam_before"),
            "samAfter": _metric(row, "sam_deg", "sam_after_deg"),
            "nccBefore": _metric(row, "ncc_before"),
            "nccAfter": _metric(row, "ncc_after"),
            "areaMae": _metric(row, "area_mae_after"),
            "qualityScore": _metric(row, "quality_score"),
            "qualityCategory": row.get("quality_category"),
            "selectionReason": row.get("selection_reason"),
            "medianShiftHR": _metric(row, "residual_median_hr"),
            "localShiftLR": _metric(row, "residual_p90_lr"),
            "proxyMae": _metric(row, "mae"),
            "clear": _metric(row, "clear_fraction"),
            "split": row.get("split"),
            "visit": _metric(row, "n"),
            "dayGap": _metric(row, "delta_days"),
            "cover": _cover_preview(root, row, image_dir / f"{stem}-cover.png"),
            "path": f"images/{stem}",
        }
        if scene_id in SHOWCASE:
            scene_payload["title"], scene_payload["landmark"] = SHOWCASE[scene_id]
        if projection_stats:
            scene_payload.update(
                {
                    "projectionBefore": _metric(
                        projection_stats, "projection_mae_before"
                    ),
                    "projectionAfter": _metric(
                        projection_stats, "projection_mae_after"
                    ),
                    "projectionSamBefore": _metric(
                        projection_stats, "projection_sam_before"
                    ),
                    "projectionSamAfter": _metric(
                        projection_stats, "projection_sam_after"
                    ),
                    "projectionDetailCosine": _metric(
                        projection_stats, "projection_detail_cosine"
                    ),
                }
            )
        scenes.append(scene_payload)
    all_rows = rows
    data = {
        "stage": "release" if len(all_rows) == 3928 else "pilot",
        "version": rows[0].get("version"),
        "retention": retention_payload(rows) if "quality_category" in rows[0] else None,
        "count": len(all_rows),
        "candidates": len(all_rows) * 16,
        "medianResidualBefore": _median(all_rows, "residual_initial_lr"),
        "medianResidualAfter": _median(all_rows, "residual_median_lr"),
        "measured": sum(_metric(r, "residual_median_lr") is not None for r in all_rows),
        "passed": sum(bool(r.get("quality_pass", False)) for r in all_rows),
        "qualityCategories": (
            {
                category: sum(r.get("quality_category") == category for r in all_rows)
                for category in CATEGORY_MINIMUMS
            }
            if "quality_category" in rows[0]
            else None
        ),
        "medianNccBefore": _median(all_rows, "ncc_before"),
        "medianNccAfter": _median(all_rows, "ncc_after"),
        "medianSamBefore": _median(all_rows, "sam_before_deg"),
        "medianSamAfter": _median(all_rows, "sam_deg"),
        "medianAreaMaeBefore": _median(all_rows, "area_mae_before"),
        "medianAreaMaeAfter": _median(all_rows, "area_mae_after"),
        "scenes": scenes,
    }
    if [scene["id"] for scene in scenes] == list(SHOWCASE) and all(
        _showcase_candidate(row) for row in chosen
    ):
        data["curated"] = True
    if projection_by_id is not None:
        metric_rows = list(projection_by_id.values())
        measured = [
            r
            for r in metric_rows
            if _metric(r, "projection_mae_before") is not None
            and _metric(r, "projection_mae_after") is not None
        ]
        data["projection"] = {
            "count": len(metric_rows),
            "measured": len(measured),
            "improved": sum(
                r["projection_mae_after"] < r["projection_mae_before"] for r in measured
            ),
            "maeBefore": _median(measured, "projection_mae_before"),
            "maeAfter": _median(measured, "projection_mae_after"),
            "samBefore": _median(measured, "projection_sam_before"),
            "samAfter": _median(measured, "projection_sam_after"),
            "detailCosine": _median(metric_rows, "projection_detail_cosine"),
        }
    if benchmarks:
        # The masked comparisons are frozen research results. Rebuilding the
        # site requires only the product rasters and this bundled snapshot.
        data["benchmarks"] = json.loads(
            Path(__file__).with_name("benchmark_results.json").read_text()
        )
    payload = json.dumps(_jsonable(data), indent=2, ensure_ascii=False)
    (output / "data.js").write_text(
        "/* Generated by worldstrat_realigned.webassets. */\n"
        f"window.WORLDSTRAT_DATA = {payload};\n",
        encoding="utf-8",
    )
    return data


def _median(rows: list[dict[str, Any]], key_name: str) -> float | None:
    values = [_metric(row, key_name) for row in rows]
    values = [x for x in values if x is not None]
    return float(np.median(values)) if values else None


def _hypot(x: float | None, y: float | None) -> float | None:
    return float(math.hypot(x, y)) if x is not None and y is not None else None
