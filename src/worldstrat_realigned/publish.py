"""Consolidate pipeline checkpoints into the portable dataset release."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rasterio.transform import Affine

from . import pipeline, source, worldcover
from .manifest import PAIR_FIELDS
from .quality import DEFAULT_MIN_QUALITY, quality_category, quality_score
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
    figures = (
        "https://raw.githubusercontent.com/simon-donike/worldstrat-realigned/"
        "5920f11a4e1a99f5f8593e1a11868b640a6cdd29/docs/handbook/figures"
    )
    full_count = len(set(PAIR_FIELDS).union(*(row.keys() for row in rows)))
    splits = Counter(row["split"] for row in rows)
    categories = Counter(row.get("quality_category") for row in rows)
    above_cutoff = [
        row
        for row in rows
        if float(row.get("quality_score") or 0) >= DEFAULT_MIN_QUALITY
    ]
    kept = Counter(row["split"] for row in above_cutoff)
    benchmark = Counter(
        row["split"]
        for row in above_cutoff
        if row["split"] in ("train", "val", "test")
        and row.get("cross_split_overlap") is False
    )
    versions = sorted(
        {str(row.get("version")) for row in rows if row.get("version") is not None}
    )
    # This DOI identifies the published v1.1.0 release only.
    doi = "10.5281/zenodo.25525586"
    doi_link = (
        f"[Zenodo DOI {doi}](https://doi.org/{doi}). "
        if rows and all(row.get("version") == "1.1.0" for row in rows)
        else ""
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
    stats = (
        f"Across all pairs, the median spectral angle is {np.median(sam):.3f}° "
        f"and the median clear overlap is {np.median(clear):.1%}."
        if sam and clear
        else "See `metadata.parquet` for measurements by scene."
    )
    if any(row.get("projection_method") for row in rows):
        raise ValueError(
            "Only the registered and color-matched SPOT targets can be published"
        )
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

WorldStrat Realigned is an **independent derivative of [WorldStrat v1.1](https://worldstrat.github.io/)** for single-image super-resolution.

For each of **{len(rows):,} scenes**, we select one of 16 **Sentinel-2** visits (10 m, 12 bands)
and pair it with a **SPOT 6/7** target (1.5 m, RGB and near-infrared). We align SPOT
to the Sentinel-2 image and match the colors in the four shared bands.

[Explore the imagery](https://worldstrat-realigned.opensr.eu/) · [GitHub](https://github.com/simon-donike/worldstrat-realigned) · [Notebooks](https://github.com/simon-donike/worldstrat-realigned/tree/main/notebooks) · [Field reference](https://worldstrat-realigned.opensr.eu/handbook/manifest.html#fields) · [Citation](#citation)

[![A road crosses the same fields in Sentinel-2 on the left and aligned SPOT on the right.]({figures}/pair.webp)](https://worldstrat-realigned.opensr.eu/?scene=Landcover-730059#compare)

*The satellites captured [Landcover-730059](https://worldstrat-realigned.opensr.eu/?scene=Landcover-730059#compare) one day apart. Follow the road across the join to see how the two images line up.*

**Paired imagery and SPOT previews are for [non-commercial use](#license-and-attribution).**
SPOT imagery © Airbus DS 2013–2021. Sentinel-2, the original labels and ESA WorldCover retain their separate CC BY 4.0 terms.
See [responsible use](#disclaimer-and-responsible-use) before sharing site-level results.

## Load one pair

With Python 3.12 or 3.13, install the [loader](https://github.com/simon-donike/worldstrat-realigned) and Hub client.

```bash
pip install huggingface_hub "git+https://github.com/simon-donike/worldstrat-realigned.git@v1.1.0"
```

This example downloads the index, notices and four GeoTIFFs for the training scene shown above.
It reads a 128 × 128 Sentinel-2 crop and resizes the same SPOT footprint to 512 × 512.

```python
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from worldstrat_realigned.dataset import read_pair

repo = "simon-donike/worldstrat-realigned"
revision = HfApi().dataset_info(repo).sha
print(revision)  # Save this SHA to reproduce the download.

def fetch(path):
    return hf_hub_download(repo, path, repo_type="dataset", revision=revision)

for name in ("NOTICE.md", "LICENSE.txt", "CITATION.cff"):
    fetch(name)

pairs = pd.read_parquet(fetch("metadata.parquet"))
row = pairs.loc[pairs["id"].eq("Landcover-730059")].iloc[0].to_dict()
for key in ("lr", "hr", "qa", "worldcover"):
    row[key] = fetch(row[key])

sample = read_pair(".", row, window=(0, 0, 128, 128), crop_size_hr=512)
print(sample["lr"].shape, sample["hr"].shape)  # (12, 128, 128) (4, 512, 512)
```

The files keep their native dimensions. Omit `crop_size_hr` to read native SPOT pixels.
See the [training guide](https://worldstrat-realigned.opensr.eu/handbook/guide.html#load) for batched crops and masks.

## Choose a training or evaluation split

Use the **`split` column in `metadata.parquet`**. Keep crops and visits from the same
scene together. The Hub split `scenes` contains all assignments.

| Split | All pairs | Score ≥ {DEFAULT_MIN_QUALITY:.2f} | Benchmark |
| --- | ---: | ---: | ---: |
| `train` | {splits["train"]:,} | {kept["train"]:,} | {benchmark["train"]:,} |
| `val` | {splits["val"]:,} | {kept["val"]:,} | {benchmark["val"]:,} |
| `test` | {splits["test"]:,} | {kept["test"]:,} | {benchmark["test"]:,} |
| `unknown` | {splits["unknown"]:,} | {kept["unknown"]:,} | 0 |
| **Total** | **{len(rows):,}** | **{kept.total():,}** | **{benchmark.total():,}** |

- **For training**, `make_dataloader` starts at `quality_score >= {DEFAULT_MIN_QUALITY:.2f}`.
  The `WorldStratRealigned` dataset class includes all scores by default.
- **For the [recommended benchmark](https://worldstrat-realigned.opensr.eu/handbook/guide.html#benchmark)**,
  pass `benchmark=True` with `split="train"`, `"val"` or `"test"`. This applies the
  same cutoff, excludes `unknown` and requires `cross_split_overlap == False`.

Nearby scenes can still be correlated. Check how a cutoff changes the mix of land cover and population strata.

## How to read the quality score

`quality_score` ranks matches from 0 to 1. Higher scores mean closer agreement
between the observations. {stats}

| Band | Score | Pairs in band | What to expect |
| --- | --- | ---: | --- |
| Tight | 0.80–1.00 | {categories["tight"]:,} | Closest matches in position and color |
| Balanced | 0.60 to below 0.80 | {categories["balanced"]:,} | Meets the default training cutoff |
| Review | Below 0.60 | {categories["review"]:,} | Check dates, masks and alignment before use |

`min_quality="balanced"` includes both Balanced and Tight. Use `quality_category="balanced"`
for the middle band alone, `min_quality="tight"` for Tight alone or `min_quality=0` for all pairs.

[![Orange Sentinel-2 contours over the original and registered SPOT images of a bend in a road.]({figures}/registration.webp)](https://worldstrat-realigned.opensr.eu/handbook/alignment.html)

*In Landcover-778433, registration reduced the median shift from 0.414 to 0.105 Sentinel-2
pixels. The pair still falls in Review because the images are 19 days apart and only 74% of the overlap is clear.*

<details>
<summary>How the pipeline chooses one visit and scores the match</summary>

For each SPOT scene, we choose the Tight visit closest in time, then the closest Balanced
visit if none are Tight. Ties go to the lower visit number. If all visits fall in Review,
we take the highest score, breaking ties by clearer coverage, closer date and lower visit number.
We check the clear mask again after alignment.

Both upper bands require reliable registration and radiometry, at least 90% clear overlap,
at most 14 days between observations and a 90th-percentile shift of at most 0.5 Sentinel-2 pixels.
We use the highest band that meets every limit. The mean absolute error (MAE) and spectral
angle compare the four shared bands on evaluation pixels.

| Band | Median shift | Spectral angle | Four-band proxy MAE |
| --- | ---: | ---: | ---: |
| Tight | ≤ 1.5 SPOT pixels | ≤ 3° | ≤ 0.020 |
| Balanced | ≤ 2.0 SPOT pixels | ≤ 4° | ≤ 0.030 |

Within a band, we multiply the clear fraction by a weighted geometric mean of geometry (40%),
spectral agreement (40%), timing (10%) and correlation (10%), then scale the result to the
band's range. The score does not estimate a probability. Missing measurements,
unreliable fits, invalid dates, cloud model errors or no clear overlap give a score of zero.
`quality_pass` tracks legacy flags and can disagree with the score.

[Scoring formula](https://worldstrat-realigned.opensr.eu/handbook/metrics.html#score) · [Retention by cutoff](https://worldstrat-realigned.opensr.eu/handbook/quality-retention.svg) · [Counts by split (CSV)](https://worldstrat-realigned.opensr.eu/handbook/quality-retention.csv)

</details>

## Files and bands

Start with `metadata.parquet`. Each path is relative to the dataset root.

| File | Hub config / split | Contents |
| --- | --- | --- |
| `metadata.parquet` | `pairs` / `scenes` | {len(rows):,} pairs, {len(PAIR_FIELDS)} fields including paths, dates, split, quality and land cover |
| `metadata_full.parquet` | `pairs_full` / `scenes` | Same rows in the same order, {full_count} fields including transforms, calibration and checksums |
| `revisits.parquet` | `revisits` / `visits` | {n_revisits:,} candidate visits with measurements and a `selected` flag |

Join pair `id` to visit `tile` to compare all candidates. Match `n` as well to find the
selected visit. Missing or conflicting split assignments become `unknown`. The full table
records the original labels in `source_splits` and the reason in `split_status`.

Each pair has four tiled Cloud-Optimized GeoTIFFs.

| Key | Grid | What to read |
| --- | --- | --- |
| `lr` | 10 m | Sentinel-2 L2A, 12 bands of float32 reflectance in B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12 order |
| `hr` | 1.5 m | SPOT red, green, blue and near-infrared, roughly matching B04, B03, B02 and B08. Divide raw uint16 values by 10,000 once. `read_pair` already does this. |
| `qa` | 10 m | Bit 0 marks invalid input, bit 1 cloud, bit 2 shadow and bit 3 SPOT support below 98% |
| `worldcover` | 10 m | ESA WorldCover 2021 class codes, with 0 for missing coverage |

Use both internal validity masks. A zero value alone cannot identify invalid pixels.
For training, combine clear `qa` pixels with `hr_valid` over the same footprint.
Bright surfaces can exceed 1.0. The eight other Sentinel-2 bands have no SPOT counterpart.

<details>
<summary>How to interpret the radiometric measurements</summary>

SPOT combines 6 m multispectral measurements and 1.5 m panchromatic detail. We use
the paired Sentinel-2 observation to calibrate the target. It can only approximate
what Sentinel-2 would measure at 1.5 m.

In the full table, `clipped_fraction` counts values outside the stored range [0, 6.5535].
`area_mae_before` and `area_mae_after` compare raw SPOT values divided by 10,000 and
the encoded target to Sentinel-2 after area averaging on the same clear pixels.
These full-scene diagnostics include fitting regions. `sam_deg` and `mae` describe
the matched low-resolution proxy on evaluation pixels.

</details>

## Land cover

[![Aligned SPOT wetland scene beside its WorldCover map and a breakdown of the five mapped classes.]({figures}/manifest.webp)](https://worldstrat-realigned.opensr.eu/handbook/manifest.html#scene)

*In Landcover-750496, herbaceous wetland covers 52.60% of the scene. Trees account for
another 25.33%. Use the class percentages when a single label hides that mix.*

**{mapped:,} of {len(rows):,} pairs** have mapped pixels. We sample the 2021 map by nearest neighbor
on the Sentinel-2 grid, regardless of the image date.

- `worldcover_valid_fraction` gives the mapped share of the whole scene.
- `worldcover_percentages_json` gives each class's percentage of mapped pixels, including cloudy areas.
- `worldcover_majority_name` gives the most frequent class. Ties go to the smaller code.
  The full table adds `worldcover_majority_class` and source tile IDs.
  With no coverage the majority is null and all percentages are zero.

## Citation

> **Please cite both datasets and the original paper.**
>
> *WorldStrat Realigned* v{", ".join(versions) if versions else "unknown"} by Simon Donike, University of Valencia ([OpenSR](https://opensr.eu/)).
> {doi_link}Cite the exact revision you used.
>
> Julien Cornebise, Ivan Oršolić and Freddie Kalaitzis.
> [*The WorldStrat Dataset*, v1.1](https://doi.org/10.5281/zenodo.15382551) (2025) and
> [*Open High-Resolution Satellite Imagery: The WorldStrat Dataset – With Application to Super-Resolution*](https://doi.org/10.52202/068431-1884) (NeurIPS 2022).

If you use the land-cover maps or percentages, also cite Zanaga et al. (2022),
[ESA WorldCover 10 m 2021 v200](https://doi.org/10.5281/zenodo.7254221).

## License and attribution

WorldStrat Realigned © Simon Donike to the extent he holds rights in the original dataset
contributions. This independent adaptation implies no endorsement by the WorldStrat
authors or data providers.

- **SPOT imagery, targets and previews.** Includes material © Airbus DS 2013–2021 under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Use the paired imagery
  for non-commercial purposes. Commercial use of SPOT material requires separate permission
  or another legal basis.
- **Sentinel-2 and original WorldStrat labels.** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Contains modified Copernicus Sentinel data {sentinel_years}, processed by Sentinel Hub.
- **Land-cover maps and proportions.** Adapted from ESA WorldCover under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data
  (2021) processed by ESA WorldCover consortium.

See [LICENSE.txt](./LICENSE.txt) for the original terms and [NOTICE.md](./NOTICE.md)
for component credits. When sharing, retain attribution, copyright and license notices,
source links, disclaimers and prior change notices. Identify your own changes.

<details>
<summary>Source labels, site selection and cloud masks</summary>

WorldStrat derived the LCCS and IPCC classes from [ESA CCI Land Cover](https://cds.climate.copernicus.eu/licences/satellite-land-cover)
and the settlement classes from the
[Global Human Settlement Layer (GHSL), GHS-SMOD R2019A](https://doi.org/10.2905/42E8BE89-54FF-464E-BE7B-BF9E64DA5218)
produced by the European Commission’s Joint Research Centre (JRC).
The [WorldStrat team](https://papers.nips.cc/paper_files/paper/2022/file/a6fe99561d9eb9c90b322afe664587fd-Supplemental-Datasets_and_Benchmarks.pdf#page=9)
also used locations from UNHCR, Amnesty International and ASMSpotter to select scenes.

Where scene classification is unavailable, the build uses the
[CloudSEN12 model](https://huggingface.co/isp-uv-es/cloudsen12_models) for cloud and
shadow masking. The dataset excludes the model weights.

</details>

## Disclaimer and responsible use

The data are provided as is, without warranties of accuracy or fitness for a
particular purpose, to the extent permitted by law. See section 5 of each
license in `LICENSE.txt`. Dates may differ, land cover may change, and
registration, masks and scores can be wrong.

The [WorldStrat datasheet](https://papers.nips.cc/paper_files/paper/2022/file/a6fe99561d9eb9c90b322afe664587fd-Supplemental-Datasets_and_Benchmarks.pdf#page=16)
describes sensitive locations in this georeferenced sample. Consider the
risks before sharing site-level results. Labels do not establish who is
present. Copyright licenses do not clear privacy or other third-party rights.

See `metadata_full.parquet` for per-scene provenance and `checksums.sha256` for file integrity.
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
