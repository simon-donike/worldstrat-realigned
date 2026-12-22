import json

import numpy as np
import pytest

from worldstrat_realigned import pipeline, quality, source


def _perfect(**changes):
    pair = dict(
        clear_fraction=1.0,
        registration_reliable=True,
        spectral_reliable=True,
        residual_median_lr=0,
        residual_median_hr=0,
        residual_p90_lr=0,
        delta_days=0,
        ncc_after=1.0,
        sam_deg=0,
        mae=0,
        n=1,
    )
    return {**pair, **changes}


def test_score_weighting_and_inclusive_categories():
    assert pipeline.quality_score(_perfect()) == 1
    assert pipeline.quality_score(_perfect(ncc_after=1.01, clear_fraction=1.1)) == 1
    assert pipeline.quality_score({}) == 0
    assert quality.quality_category(0.6) == "balanced"
    assert quality.quality_category(0.8) == "tight"
    for split in ("train", "val", "test", "unknown"):
        row = _perfect(
            split=split,
            delta_days=-14,
            clear_fraction=0.9,
            residual_median_hr=1.5,
            residual_p90_lr=0.5,
            sam_deg=3,
            mae=0.020,
            ncc_after=0.5,
        )
        pipeline.quality(row)
        # Each agreement component is exactly half. Clear scales the band width.
        assert row["quality_category"] == "tight"
        assert row["quality_score"] == pytest.approx(0.8 + 0.2 * 0.9 * 0.5)
        assert not row["quality_pass"]
    assert pipeline.quality_score(_perfect(mae=0.02)) == pytest.approx(
        0.8 + 0.2 * 0.5**0.4
    )
    assert pipeline.quality_score(_perfect(delta_days=14)) == pytest.approx(
        0.8 + 0.2 * 0.5**0.1
    )
    assert quality.legacy_quality_score(
        _perfect(
            clear_fraction=0.9,
            delta_days=-40,
            residual_median_hr=1,
            sam_deg=2,
            ncc_after=0.5,
        )
    ) == pytest.approx(0.45)


@pytest.mark.parametrize(
    "changes",
    [
        {"clear_fraction": 0},
        {"clear_fraction": None},
        {"date_mismatch": True},
        {"delta_days": None},
        {"mae": None},
        {"residual_median_hr": None},
        {"residual_p90_lr": np.nan},
        {"registration_reliable": False},
        {"registration_reliable": np.nan},
        {"sam_deg": np.inf},
        {"spectral_reliable": False},
        {"ncc_after": None},
        {"model_error": "failed"},
    ],
)
def test_unusable_fit_scores_zero(changes):
    assert pipeline.quality_score(_perfect(**changes)) == 0


@pytest.mark.parametrize(
    "changes,category",
    [
        ({"delta_days": 15}, "review"),
        ({"delta_days": -15}, "review"),
        ({"clear_fraction": 0.899}, "review"),
        ({"residual_p90_lr": 0.50001}, "review"),
        ({"sam_deg": 4.001}, "review"),
        ({"mae": 0.03001}, "review"),
        ({"residual_median_hr": 2.1}, "review"),
        ({"residual_median_hr": 2, "sam_deg": 4, "mae": 0.03}, "balanced"),
        ({"sam_deg": 3.1}, "balanced"),
        ({"residual_median_hr": 1.51}, "balanced"),
        ({"mae": 0.021}, "balanced"),
    ],
)
def test_strong_components_cannot_compensate_for_failed_limits(changes, category):
    assert (
        quality.quality_category(pipeline.quality_score(_perfect(**changes)))
        == category
    )


def test_select_closest_inside_best_band_and_use_score_for_review():
    rows = [
        _perfect(n=1, delta_days=0, mae=0.021),
        _perfect(n=2, delta_days=-3),
        _perfect(n=3, delta_days=2, mae=0.019),
        _perfect(n=4, delta_days=-2),
        _perfect(n=5, delta_days=0, mae=0.09),
        _perfect(n=6, delta_days=15),
    ]
    for row in rows:
        pipeline.quality(row)
    assert [r["n"] for r in sorted(rows, key=pipeline.rank)] == [3, 4, 2, 1, 6, 5]
    assert pipeline.selection_reason(rows[2]) == "nearest_tight"
    assert pipeline.selection_reason(rows[0]) == "nearest_balanced"
    assert pipeline.selection_reason(rows[-1]) == "best_available"
    # If all fits are unreliable, keep the clearest visit, then the closest.
    zeroes = [
        _perfect(n=1, clear_fraction=0.3),
        _perfect(n=2, delta_days=3),
        _perfect(n=3, delta_days=-1),
    ]
    for row in zeroes:
        row["spectral_reliable"] = False
        pipeline.quality(row)
    assert min(zeroes, key=pipeline.rank)["n"] == 3


def test_official_splits_preserve_duplicates_and_unknowns_for_all_visits(tmp_path):
    (tmp_path / source.SPLIT).write_text(
        "tile,split\na,train\na,train\nb,val\nc,test\nd,unknown\ne,train\ne,test\nf,\n"
    )
    (tmp_path / "metadata.csv").write_text(
        "tile,n,delta,LCCS,SMOD,area,cloud_cover,lon,lat,bounds\n"
        + "".join(
            f'{tile},{n},1,50,11,2.5,0,1,1,"[0,0,2,2]"\n'
            for tile in "abcdefg"
            for n in (2, 1)
        )
    )
    rows = source.catalogue(tmp_path)
    for tile, split, status, labels in [
        ("a", "train", "assigned", ["train", "train"]),
        ("b", "val", "assigned", ["val"]),
        ("c", "test", "assigned", ["test"]),
        ("d", "unknown", "unknown", ["unknown"]),
        ("e", "unknown", "conflict", ["train", "test"]),
        ("f", "unknown", "missing", [""]),
        ("g", "unknown", "missing", []),
    ]:
        assert [r["n"] for r in rows[tile]] == [1, 2]
        for r in rows[tile]:
            assert r["split"] == split
            assert r["split_status"] == status
            assert r["source_splits"] == labels


def test_final_support_can_change_the_winner(tmp_path, monkeypatch):
    visits = [
        _perfect(tile="example", bounds=[0, 0, 1, 1], n=n, delta_days=n) for n in (1, 2)
    ]
    for visit in visits:
        pipeline.quality(visit)
    raw = tmp_path / "source.tif"
    raw.write_bytes(b"fixture")
    hr = np.ones((4, 8, 8), dtype=np.float32)
    valid = np.ones((8, 8), dtype=bool)
    loaded = []

    def load(visit):
        loaded.append(visit["n"])
        return (
            np.ones((12, 4, 4)),
            np.zeros((4, 4), dtype="uint8"),
            None,
            visit["n"],
            {},
        )

    def warp(image, full_mask, n, *args):
        mask = full_mask.copy()
        if n == 1:
            mask[:2] = False
        return image, mask

    monkeypatch.setattr(pipeline.registration, "warp", warp)
    monkeypatch.setattr(pipeline.radiometry, "apply", lambda x, mapping: x)
    monkeypatch.setattr(pipeline, "output_metrics", lambda *args: {})
    monkeypatch.setattr(pipeline, "write_cog", lambda *args: "digest")
    pipeline._materialize(tmp_path, raw, hr, valid, [], visits, load)
    result = json.loads(pipeline.checkpoint(tmp_path, "example").read_text())
    first, second = result["revisits"]
    assert loaded == [1, 2]
    assert first["quality_category"] == "review" and first["clear_fraction"] == 0.75
    assert second["selected"] and second["selection_rank"] == 1
    assert result["pair"]["n"] == 2
    assert result["pair"]["quality_score"] == second["quality_score"]
