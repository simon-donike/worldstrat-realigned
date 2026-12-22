import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from worldstrat_realigned import benchmark as bench, bench_score, bench_report


def test_disjoint_spatial_blocks_do_not_reveal_scoring_values():
    shape = (157, 159)
    fit, tune, test = bench_score.blocks("scene", np.ones(shape, bool))
    assert min(fit.sum(), tune.sum(), test.sum()) > 1000
    assert not (tune & test).any()
    assert not (
        cv2.dilate(fit.astype("uint8"), np.ones((7, 7), np.uint8)) & (test | tune)
    ).any()
    target = np.random.default_rng(42).random((4, *shape), dtype="float32")
    altered = target.copy()
    altered[:, ~fit] = 999
    assert np.array_equal(
        bench_score.blind(target, fit), bench_score.blind(altered, fit)
    )


def test_grid_deduplicates_identity_and_always_includes_matched_control():
    grid = bench.combinations(
        ["fixed"], ["area", "psf"], ["identity", "affine"], ["none"]
    )
    assert len(grid) == 3
    assert "/".join(grid[0]) == bench.CONTROL


def test_matched_comparison_and_selector_do_not_use_test_to_choose(tmp_path):
    base = {
        "status": "ok",
        "variant": bench.CONTROL,
        **{k: 0.1 for k in bench_report.SCORES},
    }
    rows = []
    for tile in ("a", "b", "c"):
        rows.append(dict(base, tile=tile))
        rows.append(dict(base, tile=tile, variant="second", mae=0.2, tune_mae=0.05))
    rows.append(dict(base, tile="d", status="failed", reason="unsupported"))
    rows.append(dict(base, tile="d", variant="second", mae=0.001, tune_mae=0.05))
    summary = bench_report.summarize(rows, tmp_path).set_index("variant")
    result = summary.loc["second"]
    assert result.mae_paired == 3
    assert result.mae_median_delta == pytest.approx(0.1)
    assert result.mae_lower == pytest.approx(0.1)
    assert set(pd.read_parquet(tmp_path / "selected_on_tune.parquet").variant) == {
        "second"
    }
    assert (tmp_path / "failures.csv").exists()
    assert result.protocol == "guarded"
    assert summary.loc[bench.CONTROL, "geometry_scope"] == "baseline, full scene"
    assert result.mae_n == 4


def test_in_sample_cannot_be_pooled_or_selected(tmp_path):
    base = dict(tile="a", variant=bench.CONTROL, status="ok", protocol="consistency")
    base.update({k: 0.1 for k in bench_report.SCORES})
    row = dict(base, variant="stored", status="failed", reason="unsupported")
    (tmp_path / "config.json").write_text(
        json.dumps({"consistency": True, "baseline_digest": "test-version"})
    )
    summary = bench_report.summarize([base, row], tmp_path)
    assert set(summary.protocol) == {"consistency"}
    assert set(summary.baseline_digest) == {"test-version"}
    assert not (tmp_path / "selected_on_tune.parquet").exists()
    assert (tmp_path / "failures.csv").exists()
    with pytest.raises(ValueError, match="different benchmark protocols"):
        bench_report.summarize([base, dict(row, protocol="guarded")], tmp_path)


def test_benchmark_smoke_preserves_inputs_and_records_failure(monkeypatch, tmp_path):
    rng = np.random.default_rng(15)
    shape = (128, 133)
    hr = rng.uniform(100, 4000, (4, 341, 357)).astype("float32")
    target = bench_score.area(hr / 10000, shape)
    snapshot = hr.copy(), target.copy()
    pair = {
        "id": "a",
        "split": "train",
        "n": 1,
        "hr": "test.tif",
        "hr_scale": 10000,
        "hr_transform": [0.01, 0, 0, 0, -0.01, 5],
        "source": "Landcover",
        "source_lr_sha256": "a",
        "quality_pass": True,
        "warp_matrix": [1, 0, 0, 0, 1, 0],
    }
    (tmp_path / "release").mkdir()
    with rasterio.open(
        tmp_path / "release" / "test.tif",
        "w",
        driver="GTiff",
        width=357,
        height=341,
        count=4,
        dtype="uint16",
        transform=from_origin(0, 5, 0.01, 0.01),
    ) as dst:
        dst.write(np.rint(hr).astype("uint16"))
    monkeypatch.setattr(
        bench, "original_pair", lambda *a: (pair, hr, target, np.ones(shape, bool))
    )
    monkeypatch.setattr(
        bench.geo, "match", lambda *a: (None, None, {"reason": "test failure"})
    )
    grid = bench.combinations(
        ["fixed", "bounds", "sift_ransac"], ["area", "adaptive"], ["affine"], ["none"]
    )
    rows = bench.evaluate(tmp_path, tmp_path, "a", grid, save_to=tmp_path)
    for r in rows:
        if r["status"] == "ok" and r["variant"] not in ("original", "stored"):
            assert (
                bench.source.digest(tmp_path / r["target_path"]) == r["target_sha256"]
            )
    assert len(rows) == len(grid) + 2
    assert all(
        r["status"] == "failed" and r["reason"] == "test failure"
        for r in rows
        if r["variant"].startswith("sift")
    )
    assert next(r for r in rows if r["variant"] == bench.CONTROL)["mae"] < 0.0001
    assert np.array_equal(hr, snapshot[0]) and np.array_equal(target, snapshot[1])
    json.dumps(rows, allow_nan=False)


def test_rotations_never_score_a_pixel_twice():
    masks = [
        bench_score.blocks("scene", np.ones((157, 159), bool), i) for i in range(5)
    ]
    assert np.stack([test for _, _, test in masks]).sum(axis=0).max() == 1
    assert all(not np.any(test & (train | tune)) for train, tune, test in masks)


def test_native_fusion_grid_keeps_the_published_control():
    grid = bench.combinations(
        ["fixed"], ["area"], ["affine"], ["none"], ["highpass_pan"]
    )
    assert ["/".join(m) for m in grid] == [
        bench.CONTROL,
        "highpass_pan+fixed/area/affine/none",
    ]
