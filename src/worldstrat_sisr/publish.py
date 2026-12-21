"""Consolidate pipeline checkpoints into the portable dataset release."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import source


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_plain(x) for x in value.tolist()]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(x) for x in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _read_checkpoints(
    root: Path, tiles: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs, revisits = [], []
    for tile in tiles:
        path = root / "cache" / "computed" / (source.key(tile) + ".json")
        if not path.exists():
            raise FileNotFoundError(f"missing pipeline checkpoint for {tile}: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        pair = _plain(data.get("pair", {}))
        pair["id"] = str(pair.get("id", tile))
        pair["tile"] = str(pair.get("tile", tile))
        pairs.append(pair)
        for row in data.get("revisits", []):
            item = _plain(row)
            item["tile"] = str(item.get("tile", tile))
            revisits.append(item)
    return pairs, revisits


def _overlap(a: list[float], b: list[float]) -> bool:
    try:
        al, ab, ar, at = map(float, a[:4])
        bl, bb, br, bt = map(float, b[:4])
    except (TypeError, ValueError):
        return False
    return min(ar, br) > max(al, bl) and min(at, bt) > max(ab, bb)


def _cross_split_flags(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        row["cross_split_overlap"] = False
        row["cross_split_overlap_ids"] = []
    for i, left in enumerate(rows):
        for right in rows[i + 1 :]:
            if left.get("split", "unassigned") == right.get("split", "unassigned"):
                continue
            if _overlap(left.get("bounds", []), right.get("bounds", [])):
                left["cross_split_overlap"] = right["cross_split_overlap"] = True
                left["cross_split_overlap_ids"].append(right["id"])
                right["cross_split_overlap_ids"].append(left["id"])


def _table(rows: list[dict[str, Any]]) -> pa.Table:
    keys = sorted({key for row in rows for key in row})
    return pa.Table.from_pylist([{key: row.get(key) for key in keys} for row in rows])


def _write_jsonl(table: pa.Table, path: Path) -> None:
    records = table.to_pylist()
    with path.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(
                json.dumps(
                    _plain(row), sort_keys=True, ensure_ascii=False, allow_nan=False
                )
                + "\n"
            )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _data_card(rows: list[dict[str, Any]], revisits: list[dict[str, Any]]) -> str:
    splits = {}
    for row in rows:
        splits[str(row.get("split", "unassigned"))] = (
            splits.get(str(row.get("split", "unassigned")), 0) + 1
        )
    passed = sum(bool(row.get("quality_pass")) for row in rows)
    versions = sorted(
        {str(row.get("version")) for row in rows if row.get("version") is not None}
    )
    sam = [
        float(row["sam_deg"])
        for row in rows
        if isinstance(row.get("sam_deg"), (int, float))
    ]
    clear = [
        float(row["clear_fraction"])
        for row in rows
        if isinstance(row.get("clear_fraction"), (int, float))
    ]
    years = sorted({str(r["lowres_date"])[:4] for r in rows if r.get("lowres_date")})
    sentinel_years = ", ".join(years) or "2017–2022"
    stats = (
        f"Median SAM: {np.median(sam):.3f} degrees. Median clear fraction: {np.median(clear):.3f}."
        if sam and clear
        else "Quality statistics are reported in metadata.parquet."
    )
    projection = ""
    if rows and rows[0].get("projection_method"):
        projection = f"""
## Experimental back-projection

The HR target uses `{rows[0]["projection_method"]}` back-projection against
the selected Sentinel-2 B04, B03, B02 and B08 samples on clear QA pixels.
This step deliberately transfers Sentinel-2 color into the SPOT target.
The `projection_*` diagnostics measure input consistency after quantization.
The same input defines both the correction and the score. Dates, masks,
selection, proxy metrics, flags and quality decisions refer to the baseline.
The `baseline_*` fields retain its version, HR digest and output diagnostics.
The `area_*_after` fields measure the new target on the original raw comparison
support. See the [method and replay instructions](https://github.com/simon-donike/worldstrat-sisr/blob/main/BENCHMARKS.md#back-projection).
"""
        stats = "Baseline proxy diagnostics. " + stats
    return f"""---
license: cc-by-nc-4.0
task_categories:
  - image-to-image
tags:
  - remote-sensing
  - satellite-imagery
  - super-resolution
configs:
  - config_name: pairs
    default: true
    data_files: metadata.parquet
  - config_name: revisits
    data_files: revisits.parquet
---

# WorldStrat-SISR

WorldStrat-SISR is a one-observation-per-scene, single-image super-resolution
derivative of [WorldStrat v1.1](https://doi.org/10.5281/zenodo.15382551).
Each pair contains the observed 12-band Sentinel-2 L2A image and a spatially
registered, radiometrically harmonized SPOT 6/7 RGB-NIR reference. The native
full-scene dimensions are retained. The canonical HR grid is nominally 1.5 m
and LR is nominally 10 m.

## Release summary

- Pairs: **{len(rows)}**
- Candidate revisits retained in `revisits.parquet`: **{len(revisits)}**
- Quality-pass pairs: **{passed}**
- Split counts: `{json.dumps(splits, sort_keys=True)}`
- Assets: tiled Cloud-Optimized GeoTIFFs, Parquet index and JSONL mirror
- Processing version: `{", ".join(versions) if versions else "unknown"}`

{stats}
{projection}
The pair manifest contains source identifiers, dates, bounds, acquisition
geometry, masks, registration shifts and residuals, spectral metrics,
harmonization coefficients, checksums and processing provenance. The four HR
bands correspond approximately to Sentinel-2 B04, B03, B02 and B08. The other
eight Sentinel-2 bands remain LR-only because SPOT does not provide equivalent
spectral channels.

## Quality and QA

The pipeline uses cloud and validity masks, subpixel registration diagnostics
and per-scene radiometric fitting. `quality_pass` is a recommendation field,
while all retained pairs and failure flags remain available. QA raster bits
are bit 0 invalid LR, bit 1 cloud, bit 2 shadow and bit 3 invalid HR.

## License and attribution

Julien Cornebise, Ivan Oršolić and Freddie Kalaitzis created
[WorldStrat](https://worldstrat.github.io/). Please cite their
[NeurIPS 2022 paper](https://doi.org/10.52202/068431-1884) and the
[v1.1 data release](https://doi.org/10.5281/zenodo.15382551), Zenodo, June 2025.
The [independent processing code](https://github.com/simon-donike/worldstrat-sisr)
selects one observation, applies registration and radiometric corrections to
the SPOT target and derives QA masks and measurements.

The SPOT-derived HR imagery includes material © Airbus DS 2013–2021 under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Use the paired derivative for non-commercial purposes. Contains modified
Copernicus Sentinel data {sentinel_years}, processed by Sentinel Hub.
WorldStrat provides Sentinel-2 imagery and labels under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See `LICENSE.txt`
for the original terms. Where scene classification is unavailable, the build
uses the [CloudSEN12 model](https://huggingface.co/isp-uv-es/cloudsen12_models)
for cloud and shadow masking.

Read LR as float32 reflectance in B01–B09 (including B8A), B11, B12 order.
Divide uint16 HR samples by 10,000 and use the internal validity mask.
Bright surfaces can exceed 1.0. The clipped_fraction field counts values
outside the stored range [0, 6.5535]. The area_mae_before and area_mae_after
fields compare raw SPOT DN divided by 10,000 and the encoded target to
Sentinel-2 after area averaging on the same clear pixels. These full-scene
diagnostics include fitting regions. The separate sam_deg and mae fields
describe the matched low-resolution proxy on evaluation pixels.
SPOT combines 6 m multispectral measurements and 1.5 m panchromatic detail.
The HR values approximate the paired observation. They do not measure true
Sentinel-2 surface reflectance at 1.5 m. The selected observation is also
used to calibrate its target. Split labels are stored in the split column.
Missing and conflicting source assignments remain unassigned.

See `metadata.parquet` for exact
per-scene provenance and `checksums.sha256` for asset integrity.
"""


def publish(root: str | Path, tiles: list[str], *, source_root=None) -> Path:
    """Publish completed checkpoints and return the metadata Parquet path."""
    root = Path(root)
    release = root / "release"
    release.mkdir(parents=True, exist_ok=True)
    pairs, revisits = _read_checkpoints(root, list(tiles))
    _cross_split_flags(pairs)
    pair_table = _table(pairs)
    revisit_table = _table(revisits)
    pq.write_table(pair_table, release / "metadata.parquet", compression="zstd")
    pq.write_table(revisit_table, release / "revisits.parquet", compression="zstd")
    _write_jsonl(pair_table, release / "metadata.jsonl")
    license_path = Path(source_root or root) / "cache" / "LICENSE.txt"
    if license_path.exists():
        shutil.copyfile(license_path, release / "LICENSE.txt")
    (release / "README.md").write_text(_data_card(pairs, revisits), encoding="utf-8")
    checksums = []
    for path in sorted(
        p for p in release.rglob("*") if p.is_file() and p.name != "checksums.sha256"
    ):
        checksums.append(f"{_sha256(path)}  {path.relative_to(release).as_posix()}")
    (release / "checksums.sha256").write_text(
        "\n".join(checksums) + "\n", encoding="utf-8"
    )
    return release / "metadata.parquet"


__all__ = ["publish"]
