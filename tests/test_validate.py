from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
import hashlib
import json

from worldstrat_realigned import pipeline
from worldstrat_realigned.validate import (
    _category_matches,
    _curve_errors,
    _policy_errors,
    validate,
)
from worldstrat_realigned.manifest import read_pair_indexes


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
    from worldstrat_realigned import source
    from worldstrat_realigned.validate import _replay_errors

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


def _policy_row(n, days, selected=False):
    row = dict(
        tile="a",
        n=n,
        delta_days=days,
        clear_fraction=0.98,
        registration_reliable=True,
        spectral_reliable=True,
        residual_median_hr=0.5 + days * 0.1,
        residual_p90_lr=0.2,
        sam_deg=1.0,
        mae=0.01,
        ncc_after=0.9,
        date_mismatch=False,
        selected=selected,
        selection_rank=n,
    )
    pipeline.quality(row)
    return row


def test_latest_quality_policy_checks_categories_and_selection_order():
    first = _policy_row(1, 0, selected=True)
    second = _policy_row(2, 1)
    metadata = pd.DataFrame(
        [
            {
                "id": "a",
                "n": 1,
                "quality_score": first["quality_score"],
                "quality_category": first["quality_category"],
                "selection_reason": pipeline.selection_reason(first),
            }
        ]
    )
    revisits = pd.DataFrame([first, second])
    assert _category_matches(first)
    assert _policy_errors(metadata, revisits) == []

    broken = revisits.copy()
    broken.loc[0, "selection_rank"] = 2
    broken.loc[1, "selection_rank"] = 1
    broken.loc[0, "quality_category"] = "review"
    assert any(
        "selection_rank_mismatch" in error for error in _policy_errors(metadata, broken)
    )
    assert any(
        "selected_quality_category_mismatch" in error
        for error in _policy_errors(metadata, broken)
    )


def test_quality_curve_is_checked_when_published(tmp_path):
    release = tmp_path / "release"
    reports = tmp_path / "reports"
    reports.mkdir(parents=True)
    metadata = pd.DataFrame({"quality_score": [0.2, 0.6, 0.9]})
    pd.DataFrame({"threshold": [0.0, 0.5, 0.8, 1.0], "kept": [3, 2, 1, 0]}).to_csv(
        reports / "quality-retention.csv", index=False
    )
    assert _curve_errors(tmp_path, release, metadata) == []
    pd.DataFrame({"threshold": [0.0, 0.5, 0.8, 1.0], "kept": [3, 1, 1, 0]}).to_csv(
        reports / "quality-retention.csv", index=False
    )
    assert "quality_curve_kept_mismatch" in _curve_errors(tmp_path, release, metadata)


def test_slim_hosted_indexes_do_not_require_development_mirrors(tmp_path):
    release = _slim_fixture(tmp_path)
    full, errors = read_pair_indexes(release)
    assert full.num_rows == 1
    assert errors == []


def test_incomplete_release_still_requires_jsonl_mirrors(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    table = pd.DataFrame([{"id": "a", "n": 1}])
    table.to_parquet(release / "metadata.parquet")
    table.to_parquet(release / "metadata_full.parquet")
    full, errors = read_pair_indexes(release)
    assert full.num_rows == 1
    assert "metadata_jsonl_missing" in errors
    assert "metadata_full_jsonl_missing" in errors


def _slim_fixture(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    from worldstrat_realigned.manifest import PAIR_FIELDS

    table = pd.DataFrame([{field: None for field in PAIR_FIELDS}])
    table.loc[0, ["id", "n"]] = ["a", 1]
    for name in ("metadata.parquet", "metadata_full.parquet"):
        table.to_parquet(release / name)
    pd.DataFrame([{"tile": "a", "n": 1, "selected": True}]).to_parquet(
        release / "revisits.parquet"
    )
    for name in (
        "README.md",
        "LICENSE.txt",
        "NOTICE.md",
        "CITATION.cff",
    ):
        (release / name).write_text("hosted payload\n")
    paths = [
        "README.md",
        "LICENSE.txt",
        "NOTICE.md",
        "CITATION.cff",
        "metadata.parquet",
        "metadata_full.parquet",
        "revisits.parquet",
    ]
    (release / "checksums.sha256").write_text(
        "".join("0" * 64 + "  " + path + "\n" for path in paths)
    )
    return release


def test_slim_marker_requires_valid_checksums_and_safe_paths(tmp_path):
    from worldstrat_realigned.manifest import is_slim_release

    release = _slim_fixture(tmp_path)
    assert is_slim_release(release)
    checksums = release / "checksums.sha256"
    checksums.write_text("z" * 64 + "  README.md\n")
    assert not is_slim_release(release)
    checksums.write_text("0" * 64 + "  /absolute/README.md\n")
    assert not is_slim_release(release)
    checksums.write_text("0" * 64 + "  ../README.md\n")
    assert not is_slim_release(release)


def test_slim_marker_rejects_unadvertised_top_level_files(tmp_path):
    from worldstrat_realigned.manifest import is_slim_release

    release = _slim_fixture(tmp_path)
    (release / "extra.txt").write_text("not part of the hosted payload")
    assert not is_slim_release(release)
