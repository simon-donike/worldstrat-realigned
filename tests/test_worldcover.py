"""Offline tests for land-cover lookup, release publication and LR crops."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import from_bounds

from worldstrat_realigned import pipeline, source, worldcover
from worldstrat_realigned.dataset import WorldStratRealigned, read_pair
from worldstrat_realigned.publish import publish
from worldstrat_realigned.validate import validate


@pytest.fixture
def patch(tmp_path, monkeypatch):
    """Three mapped quadrants across the equator and prime meridian."""
    monkeypatch.setattr(worldcover, "PIXELS_PER_DEGREE", 4)
    monkeypatch.setattr(worldcover, "BASE", str(tmp_path) + "/")
    monkeypatch.setattr(worldcover, "MAP", "{}.tif")
    grid = {(-3, 0): "NW", (0, 0): "NE", (-3, -3): "SW"}
    monkeypatch.setattr(worldcover, "_grid", lambda cache: grid)
    for (x, y), name in grid.items():
        code = {"NW": 10, "NE": 50, "SW": 95}[name]
        pipeline.write_cog(
            tmp_path / f"{name}.tif",
            np.full((1, 12, 12), code, dtype="uint8"),
            from_bounds(x, y, x + 3, y + 3, 12, 12),
            ["Map"],
            nodata=0,
        )
    bounds = [-0.5, -0.5, 0.5, 0.5]
    return dict(
        tile="A",
        id="A",
        bounds=bounds,
        crs="EPSG:4326",
        lr_width=8,
        lr_height=6,
        lr_transform=list(from_bounds(*bounds, 8, 6))[:6],
    )


def test_native_mosaic_categorical_resampling_and_cache(tmp_path, patch, monkeypatch):
    cache = tmp_path / "cache"
    worldcover.download(cache, [patch])
    array, tiles = worldcover.aligned(cache, patch)
    assert set(tiles) == {"NW", "SW", "NE"}
    expected = np.kron([[10, 50], [95, 0]], np.ones((3, 4), dtype=int))
    np.testing.assert_array_equal(array, expected)
    summary = worldcover.summarize(array)
    assert summary["worldcover_majority_class"] == 10
    assert summary["worldcover_majority_name"] == "Tree cover"
    assert summary["worldcover_valid_fraction"] == 0.75
    shares = json.loads(summary["worldcover_percentages_json"])
    assert shares["95"] == pytest.approx(100 / 3)
    assert set(map(int, shares)) == set(worldcover.CLASSES)
    assert sum(shares.values()) == pytest.approx(100)
    worldcover._path(cache, patch).write_bytes(b"corrupt")
    worldcover.download(cache, [patch])
    monkeypatch.setattr(worldcover, "_grid", lambda cache: pytest.fail("network"))
    worldcover.download(cache, [patch])
    np.testing.assert_array_equal(worldcover.aligned(cache, patch)[0], expected)


def test_no_coverage_is_distinct_from_failed_read(tmp_path, patch, monkeypatch):
    monkeypatch.setattr(worldcover, "_grid", lambda cache: {})
    worldcover.download(tmp_path, [patch])
    array, tiles = worldcover.aligned(tmp_path, patch)
    assert not tiles and not array.any()
    summary = worldcover.summarize(array)
    assert summary["worldcover_majority_class"] is None
    assert summary["worldcover_majority_name"] is None
    assert summary["worldcover_valid_fraction"] == 0
    assert not any(json.loads(summary["worldcover_percentages_json"]).values())
    with pytest.raises(ValueError, match="class code"):
        worldcover.summarize(np.array([[5]], dtype="uint8"))
    monkeypatch.setattr(worldcover, "_grid", lambda cache: {(0, 0): "unreachable"})
    with pytest.raises(RuntimeError, match="WorldCover for B"):
        worldcover.download(tmp_path, [dict(patch, tile="B")])
    assert not worldcover._path(tmp_path, {"tile": "B"}).exists()


def test_publish_backfills_an_existing_run_and_validates_crops(tmp_path, patch):
    base = tmp_path / "base"
    cache = base / "cache"
    cache.mkdir(parents=True)
    (cache / source.SPLIT).write_text("tile,split\nA,train\nA,test\n")
    root = base / "experiments" / "trial"
    release = root / "release"
    pair = dict(
        patch,
        n=1,
        quality_pass=False,
        flags=["limited_clear_area"],
        split="unassigned",
        registration_reliable=True,
        spectral_reliable=True,
        clear_fraction=0.8,
        delta_days=0,
        residual_median_hr=0,
        residual_p90_lr=0,
        ncc_after=1,
        sam_deg=0,
        mae=0,
        selection_reason="best_available",
        hr_width=16,
        hr_height=12,
    )
    for key, shape, dtype in [
        ("lr", (12, 6, 8), "float32"),
        ("hr", (4, 12, 16), "uint16"),
        ("qa", (1, 6, 8), "uint8"),
    ]:
        transform = from_bounds(*pair["bounds"], shape[2], shape[1])
        pair[key] = f"{key}.tif"
        pair[key + "_transform"] = list(transform)[:6]
        pair[key + "_sha256"] = pipeline.write_cog(
            release / pair[key],
            np.ones(shape, dtype=dtype),
            transform,
            [key] * shape[0],
        )
    state = pipeline.checkpoint(root, "A")
    state.parent.mkdir(parents=True)
    visits = [dict(pair, n=n, selected=n == 1, selection_rank=n) for n in range(1, 17)]
    state.write_text(json.dumps({"pair": pair, "revisits": visits}))
    prior = source.digest(state)
    path = publish(root, ["A"], source_root=base)
    assert source.digest(state) == prior
    compact = pq.read_table(path).to_pylist()[0]
    assert compact == json.loads((release / "metadata.jsonl").read_text())
    assert compact["quality_score"] == 0.48
    assert compact["quality_category"] == "review"
    assert compact["split"] == "unknown" and "split_status" not in compact
    full_path = release / "metadata_full.parquet"
    record = pq.read_table(full_path).to_pylist()[0]
    assert record["split_status"] == "conflict"
    assert record["source_splits"] == ["train", "test"]
    revisits = pq.read_table(release / "revisits.parquet").to_pylist()
    assert all(r["quality_score"] == 0.48 and r["split"] == "unknown" for r in revisits)
    assert all(r["source_splits"] == record["source_splits"] for r in revisits)
    assert record["worldcover_majority_class"] == 10
    assert record["worldcover_sha256"] == source.digest(release / record["worldcover"])
    assert record["worldcover"] in (release / "checksums.sha256").read_text()
    with rasterio.open(release / record["worldcover"]) as src:
        assert src.nodata == 0 and src.dtypes == ("uint8",)
        assert list(src.transform)[:6] == pair["lr_transform"]
        full = src.read(1)
    sample = read_pair(release, compact, window=(1, 2, 4, 3))
    np.testing.assert_array_equal(sample["worldcover"], full[1:5, 2:5])
    ds = WorldStratRealigned(release, split="unknown", crop_size_lr=(3, 5))
    assert "worldcover_sha256" not in ds.metadata
    item = ds[0]
    assert item["worldcover"].shape == item["qa"].shape == (3, 5)
    assert item["worldcover"].numpy().dtype == np.uint8
    assert not len(WorldStratRealigned(release, split="train"))
    assert validate(root, expected_count=1)["valid"]

    revisits[0]["split"] = "train"
    revisits[1]["quality_score"] = 0
    pq.write_table(pa.Table.from_pylist(revisits), release / "revisits.parquet")
    record.update(
        quality_score=1.2,
        worldcover_majority_class=50,
        worldcover_percentages_json="{}",
        worldcover_sha256="wrong",
    )
    pq.write_table(pa.Table.from_pylist([record]), full_path)
    (release / "metadata_full.jsonl").write_text(json.dumps(record) + "\n")
    result = validate(root, expected_count=1)
    assert not result["valid"]
    assert "metadata_compact_mismatch" in result["errors"]
    assert "revisit_split_mismatch:A:1" in result["errors"]
    assert "revisit_quality_score_mismatch:A:2" in result["errors"]
    assert set(result["pair_checks"][0]["errors"]) >= {
        "quality_score_mismatch",
        "worldcover_majority_class_mismatch",
        "worldcover_percentages_json_mismatch",
        "worldcover_sha256_mismatch",
    }
    (release / record["worldcover"]).unlink()
    result = validate(root, expected_count=1)
    assert "missing_worldcover_file" in result["pair_checks"][0]["errors"]
