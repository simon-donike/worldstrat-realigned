"""Protect the reviewed public gallery and keep custom pilot sites usable."""

import json
from datetime import date
from pathlib import Path

import pytest
from PIL import Image

from worldstrat_sisr.webassets import SHOWCASE, _choose


def _candidate(scene_id):
    return dict(
        id=scene_id,
        source="Landcover",
        split="train",
        quality_pass=True,
        cross_split_overlap=False,
        clear_fraction=0.93,
        delta_days=-1,
        residual_initial_lr=0.45,
        residual_median_lr=0.12,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"split": "test"},
        {"quality_pass": False},
        {"cross_split_overlap": True},
        {"clear_fraction": 0.91},
        {"delta_days": -2},
        {"delta_days": None},
        {"residual_median_lr": 0.15},
        {"residual_initial_lr": 0.1},
    ],
)
def test_reviewed_gallery_rechecks_quality_and_allows_explicit_pilots(change):
    rows = [_candidate(key) for key in reversed(SHOWCASE)]
    rows.append(_candidate("spare"))
    assert [r["id"] for r in _choose(rows, None)] == list(SHOWCASE)
    rows[0].update(change)
    chosen = _choose(rows, None)
    assert rows[0] not in chosen
    assert len(chosen) == len(SHOWCASE)
    assert _choose(rows, [rows[0]["id"]]) == [rows[0]]


def test_published_gallery_has_matching_images_and_captions():
    docs = Path(__file__).resolve().parents[1] / "docs"
    payload = (docs / "data.js").read_text().split("= ", 1)[1].rstrip(";\n")
    data = json.loads(payload)
    scenes = data["scenes"]
    assert data["curated"]
    assert [s["id"] for s in scenes] == list(SHOWCASE)
    assert len({s["title"] for s in scenes}) == 8
    for scene in scenes:
        assert (scene["title"], scene["landmark"]) == SHOWCASE[scene["id"]]
        assert scene["passed"] and not scene["flags"]
        gap = date.fromisoformat(scene["lrDate"]) - date.fromisoformat(scene["hrDate"])
        assert abs(gap.days) <= 1
        assert scene["residual"] < min(scene["residualBefore"], 0.15)
        assert scene["projectionAfter"] < scene["projectionBefore"]
        for view in (
            "lr",
            "initial",
            "registered",
            "before",
            "after",
            "projected",
            "thumb",
        ):
            with Image.open(docs / f"{scene['path']}-{view}.webp") as preview:
                assert preview.format == "WEBP"
                preview.verify()
