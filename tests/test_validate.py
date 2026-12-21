from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
import hashlib
import json

from worldstrat_sisr.validate import validate


def _write(path: Path, count: int, shape=(32, 32), dtype="float32", pixel=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="COG",
        height=shape[0],
        width=shape[1],
        count=count,
        dtype=dtype,
        crs="EPSG:32631",
        transform=from_origin(0, 320, pixel, pixel),
        blocksize=128,
        compress="deflate",
    ) as dst:
        dst.write(np.ones((count, *shape), dtype=dtype))


def _sha(path):
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def test_validate_small_release(tmp_path):
    release = tmp_path / "release"
    _write(release / "lr.tif", 12)
    _write(release / "hr.tif", 4, (96, 96), "uint16", pixel=10 / 3)
    _write(release / "qa.tif", 1, dtype="uint8")
    row = {
        "id": "a",
        "lr": "lr.tif",
        "hr": "hr.tif",
        "qa": "qa.tif",
        "n": 1,
        "quality_pass": True,
        "split": "train",
        "source_splits": ["train"],
        "lr_sha256": _sha(release / "lr.tif"),
        "hr_sha256": _sha(release / "hr.tif"),
        "qa_sha256": _sha(release / "qa.tif"),
        "lr_height": 32,
        "lr_width": 32,
        "hr_height": 96,
        "hr_width": 96,
        "crs": "EPSG:32631",
        "lr_transform": [10, 0, 0, 0, -10, 320],
        "hr_transform": [10 / 3, 0, 0, 0, -10 / 3, 320],
    }
    (release / "metadata.jsonl").write_text(json.dumps(row) + "\n")
    pd.DataFrame([row]).to_parquet(release / "metadata.parquet")
    pd.DataFrame(
        [{"tile": "a", "n": n, "selected": n == 1} for n in range(1, 17)]
    ).to_parquet(release / "revisits.parquet")
    result = validate(tmp_path, expected_count=1, workers=1)
    assert result["valid"]
    assert result["n_pairs"] == 1
    assert (tmp_path / "reports" / "validation.json").exists()


def test_validate_reports_bad_pair(tmp_path):
    release = tmp_path / "release"
    _write(release / "lr.tif", 3)
    _write(release / "hr.tif", 4, (96, 96), "uint16", pixel=10 / 3)
    _write(release / "qa.tif", 1, dtype="uint8")
    row = {
        "id": "a",
        "lr": "lr.tif",
        "hr": "hr.tif",
        "qa": "qa.tif",
        "n": 1,
        "lr_sha256": _sha(release / "lr.tif"),
        "hr_sha256": _sha(release / "hr.tif"),
        "qa_sha256": _sha(release / "qa.tif"),
        "split": "train",
        "source_splits": ["train"],
    }
    (release / "metadata.jsonl").write_text(json.dumps(row) + "\n")
    pd.DataFrame([row]).to_parquet(release / "metadata.parquet")
    pd.DataFrame(
        [{"tile": "a", "n": n, "selected": n == 1} for n in range(1, 17)]
    ).to_parquet(release / "revisits.parquet")
    result = validate(tmp_path, expected_count=1, workers=1)
    assert not result["valid"]
    assert any("lr_not_12_band" in x for x in result["pair_checks"][0]["errors"])


def test_replay_checks_coefficients_even_if_release_checksums_match(tmp_path):
    import shutil
    import zipfile
    from worldstrat_sisr import source
    from worldstrat_sisr.validate import _replay_errors

    cache = tmp_path / "cache"
    release = tmp_path / "release"
    _write(release / "lr.tif", 12)
    _write(release / "hr.tif", 4, (96, 96), "uint16", pixel=10 / 3)
    path = source.cache_path(cache, "a", source.LR)
    path.parent.mkdir(parents=True)
    name = "lr_dataset/a/L2A/a-1-L2A_data.tiff"
    with zipfile.ZipFile(path, "w") as archive:
        archive.write(release / "lr.tif", name)
    spot = source.cache_path(cache, "a", source.HR)
    spot.parent.mkdir()
    shutil.copyfile(release / "hr.tif", spot)
    mapping = {"source_scale": 10000, "coefficients": [[1, 0]] * 4}
    row = {
        "id": "a",
        "n": 1,
        "source_lr": name,
        "source_lr_sha256": _sha(release / "lr.tif"),
        "lr": "lr.tif",
        "hr": "hr.tif",
        "hr_scale": 10000,
        "source_hr": "hr_dataset/a/a_ps.tiff",
        "source_hr_sha256": _sha(spot),
        "version": "1.0.2",
        "warp_matrix": [1, 0, 0, 0, 1, 0],
        "radiometry_json": json.dumps(mapping),
    }
    assert not _replay_errors(release, row, cache)
    mapping["coefficients"][0] = [1, 0.1]
    row["radiometry_json"] = json.dumps(mapping)
    assert _replay_errors(release, row, cache) == ["hr_replay_mismatch"]
