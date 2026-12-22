"""Consolidate pipeline checkpoints into the portable dataset release."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rasterio.transform import Affine

from . import pipeline, source, worldcover
from .manifest import PAIR_FIELDS
from .quality import (
    CATEGORY_MINIMUMS,
    DEFAULT_MIN_QUALITY,
    quality_category,
    quality_score,
)
from .retention import write_retention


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
    root: Path, tiles: list[str], cache: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs, revisits = [], []
    splits = source.split_table(cache) if (cache / source.SPLIT).exists() else None
    for tile in tiles:
        path = root / "cache" / "computed" / (source.key(tile) + ".json")
        if not path.exists():
            raise FileNotFoundError(f"missing pipeline checkpoint for {tile}: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        pair = _plain(data.get("pair", {}))
        pair["id"] = str(pair.get("id", tile))
        pair["tile"] = str(pair.get("tile", tile))
        if (
            pair.get("baseline_version", pair.get("version", pipeline.VERSION))
            != pipeline.VERSION
        ):
            raise ValueError(
                f"{tile} uses an older selection policy. Recompute before publishing."
            )
        labels = splits[tile] if splits is not None else pair.get("source_splits")
        if labels is None:
            label = pair.get("split")
            labels = [label] if label and label != "unassigned" else []
        fields = source.split_fields(labels)
        score = quality_score(pair)
        pair.update(
            fields, quality_score=score, quality_category=quality_category(score)
        )
        pairs.append(pair)
        for row in data.get("revisits", []):
            item = _plain(row)
            item["tile"] = str(item.get("tile", tile))
            score = quality_score(item)
            item.update(
                fields, quality_score=score, quality_category=quality_category(score)
            )
            revisits.append(item)
    return pairs, revisits


def _write_worldcover(cache, release, pairs, workers):
    worldcover.download(cache, pairs, workers)
    for pair in pairs:
        array, tiles = worldcover.aligned(cache, pair)
        ident = source.key(pair["tile"])
        path = f"worldcover/{ident[:2]}/{ident}.tif"
        digest = pipeline.write_cog(
            release / path,
            array[None],
            Affine(*pair["lr_transform"]),
            ["ESA WorldCover 2021 v200"],
            nodata=0,
        )
        pair.update(
            worldcover=path,
            worldcover_sha256=digest,
            worldcover_version=worldcover.VERSION,
            worldcover_tiles=tiles,
            **worldcover.summarize(array),
        )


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
            if left["split"] == right["split"]:
                continue
            if _overlap(left.get("bounds", []), right.get("bounds", [])):
                left["cross_split_overlap"] = right["cross_split_overlap"] = True
                left["cross_split_overlap_ids"].append(right["id"])
                right["cross_split_overlap_ids"].append(left["id"])


def _table(rows: list[dict[str, Any]], *, columns=()) -> pa.Table:
    keys = sorted({key for row in rows for key in row}.union(columns))
    return pa.Table.from_pylist([{key: row.get(key) for key in keys} for row in rows])


def _write_jsonl(table: pa.Table, path: Path) -> None:
    records = table.to_pylist()
    with path.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(
                json.dumps(_plain(row), ensure_ascii=False, allow_nan=False) + "\n"
            )


def _write_pair_indexes(stage: Path, full: pa.Table) -> None:
    # Select from the same Arrow table so types, nulls and row order agree.
    for stem, table in (
        ("metadata_full", full),
        ("metadata", full.select(PAIR_FIELDS)),
    ):
        pq.write_table(table, stage / f"{stem}.parquet", compression="zstd")
        _write_jsonl(table, stage / f"{stem}.jsonl")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _data_card(rows: list[dict[str, Any]], n_revisits: int) -> str:
    full_count = len(set(PAIR_FIELDS).union(*(row.keys() for row in rows)))
    splits = {}
    for row in rows:
        splits[row["split"]] = splits.get(row["split"], 0) + 1
    categories = {
        label: sum(row.get("quality_category") == label for row in rows)
        for label in CATEGORY_MINIMUMS
    }
    kept = sum(row.get("quality_score", 0) >= DEFAULT_MIN_QUALITY for row in rows)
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
    mapped = sum(bool(r.get("worldcover_valid_fraction")) for r in rows)
    benchmark = {
        split: sum(
            r.get("split") == split
            and float(r.get("quality_score") or 0) >= DEFAULT_MIN_QUALITY
            and r.get("cross_split_overlap") is False
            for r in rows
        )
        for split in ("train", "val", "test")
    }
    benchmark_total = sum(benchmark.values())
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
In `metadata_full.parquet`, the `projection_*` diagnostics measure input
consistency after quantization.
The same input defines both the correction and the score. Dates, masks,
selection, proxy metrics, flags and quality decisions refer to the baseline.
The `baseline_*` fields retain its version, HR digest and output diagnostics.
The `area_*_after` fields measure the new target on the original raw comparison
support. See the [method and replay instructions](https://simon-donike.github.io/worldstrat-realigned/handbook/benchmarks.html#back-projection).
"""
        stats = "Baseline proxy diagnostics. " + stats
    return f"""---
pretty_name: WorldStrat Realigned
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
    data_files:
      - split: scenes
        path: metadata.parquet
  - config_name: pairs_full
    data_files:
      - split: scenes
        path: metadata_full.parquet
  - config_name: revisits
    data_files:
      - split: visits
        path: revisits.parquet
---

# WorldStrat Realigned

**Global scenes, aligned for single-image super-resolution.** Simon Donike
developed WorldStrat Realigned at the Universitat de València within the
[OpenSR project](https://opensr.eu/) as an independent adaptation of
[WorldStrat v1.1](https://doi.org/10.5281/zenodo.15382551).
Each pair contains the observed 12-band Sentinel-2 L2A image and a spatially
registered, radiometrically harmonized SPOT 6/7 RGB-NIR reference. The native
full-scene dimensions are retained. The canonical HR grid is nominally 1.5 m
and LR is nominally 10 m.

**Non-commercial use for the paired imagery.** Includes material © Airbus DS
2013–2021. See [license and attribution](#license-and-attribution) and the
[disclaimer](#disclaimer-and-responsible-use) before use.
The [field reference](https://simon-donike.github.io/worldstrat-realigned/handbook/manifest.html)
and [Colab notebooks](https://github.com/simon-donike/worldstrat-realigned/tree/main/notebooks)
show how to choose a subset and load matching crops.

## Load one pair

Install the [Python loader](https://github.com/simon-donike/worldstrat-realigned)
and `huggingface_hub`. This example resolves the repository revision once,
then downloads the index, notices and four files for one training scene.
Reuse the printed SHA to reproduce the same selection.

```python
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from worldstrat_realigned.dataset import read_pair

repo = "simon-donike/worldstrat-realigned"
revision = HfApi().dataset_info(repo).sha
print(revision)

def fetch(path):
    return hf_hub_download(repo, path, repo_type="dataset", revision=revision)

for name in ("NOTICE.md", "LICENSE.txt", "CITATION.cff"):
    fetch(name)
pairs = pd.read_parquet(fetch("metadata.parquet"))
train = pairs.loc[
    pairs["split"].eq("train") & pairs["quality_score"].ge(0.60)
    & pairs["cross_split_overlap"].eq(False)
]
row = train[train.source == "Landcover"].sort_values("id").iloc[0].to_dict()
for key in ("lr", "hr", "qa", "worldcover"):
    row[key] = fetch(row[key])
sample = read_pair(Path("."), row, window=(0, 0, 128, 128), crop_size_hr=512)
print(sample["lr"].shape, sample["hr"].shape)  # (12, 128, 128) (4, 512, 512)
```

## Citation

Donike, Simon. *WorldStrat Realigned* [dataset], version {", ".join(versions) if versions else "unknown"}.
Universitat de València, OpenSR. Cite this repository and the exact
Hugging Face revision you used. Please also cite the
original WorldStrat dataset and paper, and ESA WorldCover when using maps or
class percentages.

## Release summary

- Pairs: **{len(rows)}**
- Candidate revisits retained in `revisits.parquet`: **{n_revisits}**
- At the default training cutoff of {DEFAULT_MIN_QUALITY:.2f} or above: **{kept}** pairs across all splits
- Mutually exclusive quality categories: `{json.dumps(categories)}`
- Split counts: `{json.dumps(splits, sort_keys=True)}`
- Assets: tiled Cloud-Optimized GeoTIFFs, three Parquet indexes
- Processing version: `{", ".join(versions) if versions else "unknown"}`
- Recommended benchmark: **{benchmark_total} pairs** after requiring `split` in
  `train`, `val` or `test`, `quality_score >= {DEFAULT_MIN_QUALITY:.2f}` and
  `cross_split_overlap == false`. Counts are train **{benchmark["train"]}**,
  val **{benchmark["val"]}**, test **{benchmark["test"]}**. Do not split crops
  or visits randomly.

{stats}
{projection}
Use `metadata.parquet` (configuration `pairs`, split `scenes`) to filter and load scenes.
Its {len(PAIR_FIELDS)} fields include the four file paths, split and overlap warning,
dates, location, land cover and quality measurements. `metadata_full.parquet`
(`pairs_full`, split `scenes`) contains the same rows in the same order. Its {full_count} fields
include processing diagnostics, transforms, calibration coefficients and file
checksums. Match the pair `id` to `tile` in
`revisits.parquet` (`revisits`, split `visits`) and use `n` to identify the selected visit.

Each configuration is a table of records. The paths are relative to the
dataset root. Filter the **`split` column** before training, even if a Hub
client calls the entire table `train`. For a conservative evaluation, exclude
`unknown` and rows with `cross_split_overlap=true` from all partitions.
Use `benchmark=True` with an explicit training, validation or test split in
the local loader. Nearby scenes can still be correlated. Quality filtering
can change the representation of land cover and population strata.

The four HR bands correspond approximately to Sentinel-2 B04, B03, B02 and B08. The other
eight Sentinel-2 bands remain LR-only because SPOT does not provide equivalent
spectral channels.

## Quality and QA

Each scene contributes one pair. We take the closest Tight visit in time,
then the closest Balanced visit if no Tight one exists. Ties use the lower
visit number. Otherwise we keep the highest scoring Review visit, breaking
ties by clearer coverage, closer date and lower visit number. We check the
final warped clear mask before committing the winner. The full time stack
has measurements in `revisits.parquet`, with one selected visit per scene.

`quality_score` is a match index from 0 to 1, with higher values indicating
better agreement. Use `min_quality="balanced"` (the loader default) to include
Balanced and Tight, `min_quality="tight"` for Tight only or `min_quality=0`
for all. Use `quality_category="balanced"` for the middle band alone.
See [kept and dropped curves](https://simon-donike.github.io/worldstrat-realigned/handbook/quality-retention.svg) and [counts for each
split](https://simon-donike.github.io/worldstrat-realigned/handbook/quality-retention.csv) at inclusive cutoffs every 0.01.

| Category | Score | Median shift (SPOT px) | SAM | Four-band proxy MAE |
| --- | --- | --- | --- | --- |
| Tight | 0.80 to 1.00 | ≤ 1.5 | ≤ 3° | ≤ 0.020 |
| Balanced | 0.60 to below 0.80 | ≤ 2.0 | ≤ 4° | ≤ 0.030 |
| Review | below 0.60 | Remaining pairs | | |

Both upper bands require reliable registration and radiometry, ≥90% clear
overlap, ≤14 days apart and p90 shift ≤0.5 Sentinel-2 pixels. Use the highest
band whose limits all hold. The band protects against one good measurement
hiding a poor one. Within bounds L and U the score is
`L + (U − L) × clear_fraction × G^0.4 × S^0.4 × T^0.1 × N^0.1`.
For `f(x) = 1/(1+x²)`, geometry G uses f of the larger of median HR shift / 1.5
and p90 LR shift / 0.5. Spectral agreement S uses f of the larger of SAM / 3°
and MAE / 0.020. T is f of the absolute day gap / 14. N is post-registration
correlation clipped to [0,1]. Missing measurements, unreliable fits, invalid
dates, cloud model errors or no clear overlap score zero. This is a fixed
ordering, not a probability. See the [score definition](https://simon-donike.github.io/worldstrat-realigned/handbook/metrics.html#score).

`quality_pass` records absence of legacy flags and can disagree with the score.
QA raster bits are bit 0 invalid LR, bit 1 cloud, bit 2 shadow and bit 3 HR
support below 98%. For training, combine clear QA pixels with the HR validity mask.

## Land cover

`worldcover` points to a single-band UInt8 GeoTIFF on the Sentinel-2 grid.
It samples the 2021 map by nearest neighbor regardless of acquisition date.
{mapped} of {len(rows)} pairs have mapped pixels. Code 0 means no data.
`worldcover_majority_class` and `worldcover_majority_name` identify the most
frequent class, with ties going to the smaller code. Decode
`worldcover_percentages_json` as a map from class codes to percentages of
mapped pixels across the entire patch, including cloudy areas.
`worldcover_valid_fraction` gives the mapped share of the patch. With no
coverage the majority is null and all percentages are zero. The numeric
majority code and source tile IDs are in `metadata_full.parquet`.

The sidecars adapt [ESA WorldCover 10 m 2021 v200](https://doi.org/10.5281/zenodo.7254221)
by Zanaga et al. (2022), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data
(2021) processed by ESA WorldCover consortium.

## License and attribution

Julien Cornebise, Ivan Oršolić and Freddie Kalaitzis created
[WorldStrat](https://worldstrat.github.io/). Please cite their
[NeurIPS 2022 paper](https://doi.org/10.52202/068431-1884) and the
[v1.1 data release](https://doi.org/10.5281/zenodo.15382551), Zenodo, June 2025.
The [independent processing code](https://github.com/simon-donike/worldstrat-realigned)
selects one observation, applies registration and radiometric corrections to
the SPOT target and derives QA masks and measurements.

WorldStrat Realigned © Simon Donike to the extent he holds rights in the
original dataset contributions. This independent adaptation implies no endorsement by the source
authors or data providers. The SPOT-derived HR imagery includes material
© Airbus DS 2013–2021 under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Use the paired derivative for non-commercial purposes. Contains modified
Copernicus Sentinel data {sentinel_years}, processed by Sentinel Hub.
WorldStrat provides Sentinel-2 imagery and labels under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The paired product's
license leaves the separate CC BY permissions intact. See `LICENSE.txt`
for the original terms and `NOTICE.md` in the distribution for component
credits. When sharing, retain attribution, copyright and license notices,
source links, disclaimers and prior change notices. Identify your own changes.
Commercial use of SPOT material requires separate permission or another
legal basis. Where scene classification is unavailable, the build
uses the [CloudSEN12 model](https://huggingface.co/isp-uv-es/cloudsen12_models)
for cloud and shadow masking. The model weights are excluded.

## Reading the rasters

Read LR as float32 reflectance in B01, B02, B03, B04, B05, B06, B07, B08,
B8A, B09, B11, B12 order. Divide raw uint16 HR samples by 10,000 once.
Use both internal validity masks. Zero alone does not identify invalid pixels.
Bright surfaces can exceed 1.0. In the full table, `clipped_fraction` counts values
outside the stored range [0, 6.5535]. The area_mae_before and area_mae_after
fields compare raw SPOT DN divided by 10,000 and the encoded target to
Sentinel-2 after area averaging on the same clear pixels. These full-scene
diagnostics include fitting regions. The separate sam_deg and mae fields
describe the matched low-resolution proxy on evaluation pixels.

## Disclaimer and responsible use

The data are provided as is, without warranties of accuracy or fitness for a
particular purpose, to the extent permitted by law. See section 5 of each
license in `LICENSE.txt`. Dates may differ, land cover may change, and
registration, masks and scores can be wrong.

The [WorldStrat datasheet](https://papers.nips.cc/paper_files/paper/2022/file/a6fe99561d9eb9c90b322afe664587fd-Supplemental-Datasets_and_Benchmarks.pdf#page=16)
describes sensitive locations in this georeferenced sample. Consider the
risks before sharing site-level results. Labels do not establish who is
present. Copyright licenses do not clear privacy or other third-party rights.

SPOT combines 6 m multispectral measurements and 1.5 m panchromatic detail.
The HR values approximate the paired observation. They do not measure true
Sentinel-2 surface reflectance at 1.5 m. The selected observation is also
used to calibrate its target. Split labels are stored in the split column.
Missing or conflicting assignments use `unknown`. In the full table,
`source_splits` keeps every original label and `split_status` records the reason.

See `metadata_full.parquet` for exact
per-scene provenance and `checksums.sha256` for asset integrity.
"""


def publish(root: str | Path, tiles: list[str], *, source_root=None, workers=4) -> Path:
    """Publish completed checkpoints and return the metadata Parquet path."""
    root = Path(root)
    release = root / "release"
    release.mkdir(parents=True, exist_ok=True)
    cache = Path(source_root or root) / "cache"
    pairs, revisits = _read_checkpoints(root, list(tiles), cache)
    if any("lr" in pair for pair in pairs):
        _write_worldcover(cache, release, pairs, workers)
    _cross_split_flags(pairs)
    pair_table = _table(pairs, columns=PAIR_FIELDS)
    revisit_table = _table(revisits)
    # A refresh may be adding sidecars to an existing, readable release.
    # Finish writing all indexes before replacing any of the old ones.
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        _write_pair_indexes(stage, pair_table)
        write_retention(pairs, stage)
        pq.write_table(revisit_table, stage / "revisits.parquet", compression="zstd")
        license_path = cache / "LICENSE.txt"
        if license_path.exists():
            shutil.copyfile(license_path, stage / "LICENSE.txt")
        (stage / "README.md").write_text(
            _data_card(pairs, len(revisits)), encoding="utf-8"
        )
        for path in stage.iterdir():
            path.replace(release / path.name)
    checksums = []
    for path in sorted(
        p for p in release.rglob("*") if p.is_file() and p.name != "checksums.sha256"
    ):
        checksums.append(f"{_sha256(path)}  {path.relative_to(release).as_posix()}")
    source.atomic_bytes(
        release / "checksums.sha256", ("\n".join(checksums) + "\n").encode()
    )
    return release / "metadata.parquet"


__all__ = ["publish"]
