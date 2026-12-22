"""Cache native ESA WorldCover 2021 v200 windows and sample them on the LR grid."""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject, Resampling
from rasterio.windows import Window

from . import source

BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
VERSION = "2021-v200"
GRID = "esa_worldcover_grid.geojson"
GRID_SHA256 = "eeb5074bf182c411b3872b2494f6514401ecd9ba8ba0c353fe282f1e2b822f5b"
MAP = "v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"
PIXELS_PER_DEGREE = 12000
CLASSES = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}


def _grid(cache):
    path = cache / GRID
    if not path.is_file() or source.digest(path) != GRID_SHA256:
        response = requests.get(BASE + GRID, timeout=(15, 60))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != GRID_SHA256:
            raise IOError("Unexpected ESA WorldCover grid")
        source.atomic_bytes(path, response.content)
    return {
        tuple(feature["geometry"]["coordinates"][0][0]): feature["properties"][
            "ll_tile"
        ]
        for feature in json.loads(path.read_bytes())["features"]
    }


def _extent(bounds):
    """Outward-rounded edges in global native pixels, positive north and east."""
    west, south, east, north = (x * PIXELS_PER_DEGREE for x in bounds)
    return math.floor(west), math.floor(south), math.ceil(east), math.ceil(north)


def _fetch(extent, grid):
    west, south, east, north = extent
    scale = PIXELS_PER_DEGREE
    size = 3 * scale
    chip = np.zeros((north - south, east - west), dtype="uint8")
    tiles = []
    for y in range(south // size * size, north, size):
        for x in range(west // size * size, east, size):
            tile = grid.get((x // scale, y // scale))
            if tile is None:
                # Do not silently substitute zeros if a listed tile fails to open.
                continue
            left, right = max(west, x), min(east, x + size)
            bottom, top = max(south, y), min(north, y + size)
            window = Window(left - x, y + size - top, right - left, top - bottom)
            with rasterio.open(BASE + MAP.format(tile)) as src:
                if (
                    src.crs.to_epsg() != 4326
                    or src.shape != (size, size)
                    or src.dtypes != ("uint8",)
                    or src.nodata != 0
                    or not src.transform.almost_equals(
                        from_origin(
                            x / scale, (y + size) / scale, 1 / scale, 1 / scale
                        ),
                        precision=1e-10,
                    )
                ):
                    raise ValueError(f"Unexpected WorldCover grid for {tile}")
                chip[north - top : north - bottom, left - west : right - west] = (
                    src.read(1, window=window)
                )
            tiles.append(tile)
    return chip, tiles


def _path(cache, row):
    return cache / "worldcover-v200" / (source.key(row["tile"]) + ".npz")


def _load(cache, row):
    extent = _extent(row["bounds"])
    west, south, east, north = extent
    with np.load(_path(cache, row), allow_pickle=False) as data:
        chip = data["chip"]
        if (
            tuple(data["extent"]) != extent
            or chip.shape != (north - south, east - west)
            or chip.dtype != np.uint8
            or not np.isin(chip, [0, *CLASSES]).all()
        ):
            raise ValueError(f"Invalid WorldCover window for {row['tile']}")
        return chip, data["tiles"].tolist()


def download(cache: Path, rows, workers=4):
    """Read only intersecting COG blocks. Keep native windows for offline replay."""
    (cache / "worldcover-v200").mkdir(parents=True, exist_ok=True)
    pending = []
    for row in rows:
        try:
            _load(cache, row)
        except (
            OSError,
            EOFError,
            ValueError,
            KeyError,
            zipfile.BadZipFile,
            zlib.error,
        ):
            pending.append(row)
    if not pending:
        return
    grid = _grid(cache)

    def save(row):
        extent = _extent(row["bounds"])
        with rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            GDAL_HTTP_MAX_RETRY="3",
            GDAL_HTTP_RETRY_DELAY="2",
            GDAL_HTTP_TIMEOUT="60",
        ):
            chip, tiles = _fetch(extent, grid)
        if not np.isin(chip, [0, *CLASSES]).all():
            raise ValueError(f"Unexpected WorldCover code for {row['tile']}")
        buf = io.BytesIO()
        np.savez_compressed(buf, chip=chip, extent=extent, tiles=tiles)
        source.atomic_bytes(_path(cache, row), buf.getvalue())

    # Nearby scenes often reuse the same remote TIFF header and blocks.
    pending.sort(key=lambda r: tuple(math.floor(v / 3) for v in r["bounds"][:2]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(save, row): row["tile"] for row in pending}
        for i, job in enumerate(as_completed(tasks), 1):
            try:
                job.result()
            except Exception as exc:
                raise RuntimeError(
                    f"Error fetching WorldCover for {tasks[job]}"
                ) from exc
            if i == 1 or i % 200 == 0 or i == len(tasks):
                print(f"Cached WorldCover for {i}/{len(tasks)} scenes", flush=True)


def aligned(cache, row):
    """Return one categorical class per Sentinel-2 pixel and the source tile IDs."""
    chip, tiles = _load(cache, row)
    west, _, _, north = _extent(row["bounds"])
    scale = PIXELS_PER_DEGREE
    array = np.zeros((row["lr_height"], row["lr_width"]), dtype="uint8")
    reproject(
        chip,
        array,
        src_transform=from_origin(west / scale, north / scale, 1 / scale, 1 / scale),
        src_crs="EPSG:4326",
        dst_transform=Affine(*row["lr_transform"]),
        dst_crs=row["crs"],
        src_nodata=0,
        dst_nodata=0,
        resampling=Resampling.nearest,
    )
    return array, tiles


def summarize(array):
    """Calculate percentages from the saved patch, independently of cloud masks."""
    counts = np.bincount(array.ravel(), minlength=101)
    valid = int(array.size - counts[0])
    if sum(counts[code] for code in CLASSES) != valid:
        raise ValueError("Unexpected WorldCover class code")
    majority = max(CLASSES, key=lambda code: counts[code]) if valid else None
    percentages = {
        str(code): 100.0 * int(counts[code]) / valid if valid else 0.0
        for code in CLASSES
    }
    return {
        "worldcover_majority_class": majority,
        "worldcover_majority_name": CLASSES.get(majority),
        "worldcover_percentages_json": json.dumps(percentages, separators=(",", ":")),
        "worldcover_valid_fraction": valid / array.size,
    }
