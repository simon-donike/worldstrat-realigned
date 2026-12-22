"""Build local assets for the selection chapter.

The script reads one scene through Parquet filters and can be rerun against a
copied release with ``--release``. It has no network inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import rasterio
from PIL import Image

from worldstrat_realigned.cli import DEFAULT_ROOT

TILE = "Landcover-750496"
FIELDS = (
    "n",
    "selected",
    "selection_rank",
    "quality_pass",
    "quality_score",
    "quality_category",
    "clear_fraction",
    "delta_days",
    "residual_median_lr",
    "residual_p90_lr",
    "sam_deg",
    "mae",
    "ncc_after",
    "flags",
)


def _scene_row(release: Path) -> dict:
    table = pq.read_table(
        release / "metadata_full.parquet",
        columns=["id", "qa", "lr"],
        filters=[("id", "=", TILE)],
    )
    if table.num_rows != 1:
        raise ValueError(f"Expected one pair row for {TILE}, got {table.num_rows}")
    return table.to_pylist()[0]


def _write_candidates(release: Path, output: Path) -> None:
    table = pq.read_table(
        release / "revisits.parquet",
        columns=list(FIELDS),
        filters=[("tile", "=", TILE)],
    )
    rows = sorted(table.to_pylist(), key=lambda row: row["n"])
    if len(rows) != 16 or sum(bool(row["selected"]) for row in rows) != 1:
        raise ValueError(f"Expected 16 visits and one selection for {TILE}")
    data = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    (output / "selection-data.js").write_text(
        f"window.HANDBOOK_SELECTION = {data};\n", encoding="utf-8"
    )


def _write_lr(release: Path, output: Path, pair: dict) -> None:
    with rasterio.open(release / pair["lr"]) as source:
        image = source.read([4, 3, 2]).astype("float32")
    if image.ndim != 3 or image.shape[0] != 3 or not np.isfinite(image).any():
        raise ValueError("LR preview did not contain three finite RGB bands")
    finite = np.isfinite(image)
    low, high = np.nanpercentile(np.where(finite, image, np.nan), (1, 99), axis=(1, 2))
    scale = np.maximum(high - low, 1e-6)[:, None, None]
    rgb = np.clip((image - low[:, None, None]) / scale, 0, 1)
    rgb = np.where(finite, rgb, 0)
    h, w = rgb.shape[1:]
    preview = Image.fromarray(np.moveaxis((rgb * 255 + 0.5).astype("uint8"), 0, -1))
    preview = preview.resize((w * 4, h * 4), Image.Resampling.BICUBIC)
    preview.save(output / "selection-lr.webp", quality=92, method=6)


def _write_qa(release: Path, output: Path, pair: dict) -> None:
    with rasterio.open(release / pair["qa"]) as source:
        qa = source.read(1)
    values = set(np.unique(qa).tolist())
    if not values.issubset(set(range(16))):
        raise ValueError(f"Unexpected QA values: {sorted(values)}")
    # Bit definitions match masks.py and the release card. Later assignments
    # intentionally make the highest-priority visible category win.
    rgb = np.full((*qa.shape, 3), [247, 249, 250], dtype="uint8")
    rgb[(qa & 1) != 0] = [130, 143, 156]  # invalid LR
    rgb[(qa & 2) != 0] = [225, 125, 87]  # cloud
    rgb[(qa & 4) != 0] = [86, 126, 181]  # shadow
    rgb[(qa & 8) != 0] = [198, 155, 68]  # invalid HR support
    h, w = qa.shape
    image = Image.fromarray(rgb, "RGB").resize((w * 4, h * 4), Image.Resampling.NEAREST)
    image.save(output / "selection-qa.png", optimize=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release",
        type=Path,
        default=DEFAULT_ROOT / "release",
        help="release directory containing metadata_full.parquet and revisits.parquet",
    )
    parser.add_argument("--output", type=Path, default=Path("docs/handbook/assets"))
    args = parser.parse_args(argv)
    release, output = args.release.expanduser().resolve(), args.output
    output.mkdir(parents=True, exist_ok=True)
    pair = _scene_row(release)
    _write_candidates(release, output)
    _write_lr(release, output, pair)
    _write_qa(release, output, pair)


if __name__ == "__main__":
    main()
