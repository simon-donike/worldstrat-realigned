"""Offline inventory of original WorldStrat files, independent of any alignment run."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import source


def _check_tile(cache, tile, records, hr, lr, native):
    row = {
        "tile": tile,
        "bounds": records[0]["bounds"],
        "split": records[0]["split"],
        "highres_date": records[0]["highres_date"],
        "lowres_dates": [r["lowres_date"] for r in records],
    }
    if "source_splits" in records[0]:
        row.update(source.split_fields(records[0]["source_splits"]))
    members = {m.filename: m for m in hr}
    products = {"spot": "ps"}
    if native:
        products.update(pan="pan", rgbn="rgbn")
    for folder, product in products.items():
        name = f"hr_dataset/{tile}/{tile}_{product}.tiff"
        path = (
            source.cache_path(cache, tile, source.HR)
            if folder == "spot"
            else source.native_path(cache, tile, product)
        )
        if name not in members or not source.valid_tiff(path, members[name]):
            raise IOError(f"Missing or corrupt original {name} at {path}")
        row[folder] = path.relative_to(cache).as_posix()
        row[folder + "_source"] = name
        row[folder + "_sha256"] = source.digest(path)

    path = source.cache_path(cache, tile, source.LR)
    visits = [f"lr_dataset/{tile}/L2A/{tile}-{n}-L2A_data.tiff" for n in range(1, 17)]
    names = {m.filename for m in lr}
    if [r["n"] for r in records] != list(range(1, 17)) or not names.issuperset(visits):
        raise ValueError(f"Incomplete L2A revisit index for {tile}")
    if not source.valid_zip(path, lr):
        raise IOError(f"Missing or corrupt original L2A archive for {tile} at {path}")
    row.update(
        s2=path.relative_to(cache).as_posix(),
        s2_sha256=source.digest(path),
        s2_visits=visits,
        s2_members=sorted(names),
    )
    return row


def verify_sources(root, *, limit=None, workers=4, native=True):
    """Check CRCs for every file and index the byte-preserved originals."""
    cache = Path(root) / "cache"
    for name, md5 in source.CHECKSUMS.items():
        if source.digest(cache / name, "md5") != md5:
            raise IOError(f"Invalid source table: {name}")
    scenes = source.catalogue(cache)
    tiles = source.ids(scenes, limit)
    if len(tiles) != (limit or 3928):
        raise ValueError("Unexpected WorldStrat tile count")
    hr = source.index(
        cache, source.HR, ("_pan.tiff", "_ps.tiff", "_rgbn.tiff"), offline=True
    )
    lr = source.index(cache, source.LR, offline=True)

    def verify(tile):
        return _check_tile(cache, tile, scenes[tile], hr[tile], lr[tile], native)

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(verify, tiles), 1):
            rows.append(row)
            if i % 200 == 0 or i in (1, len(tiles)):
                print(f"Verified sources for {i}/{len(tiles)} scenes", flush=True)
    # Subset checks never replace a complete inventory.
    stem = "sources" if native else "sources-pairs"
    if limit is not None and limit < 3928:
        stem += f"-{limit}"
    out = cache / f"{stem}.parquet"
    temp = out.with_suffix(".parquet.part")
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {
            "source": "https://doi.org/10.5281/zenodo.15382551",
            "spot_archive": source.HR,
            "s2_archive": source.LR,
        }
    )
    pq.write_table(table, temp, compression="zstd")
    temp.replace(out)
    return out
