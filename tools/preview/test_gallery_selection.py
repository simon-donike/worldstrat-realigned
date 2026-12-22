"""Protect the reviewed public gallery and keep custom pilot sites usable."""

import json
from datetime import date
from pathlib import Path

import pytest
from PIL import Image

from webassets import SHOWCASE, _choose


def _candidate(scene_id):
    return dict(
        id=scene_id,
        source="Landcover",
        split="train",
        quality_pass=True,
        quality_category="tight",
        flags=[],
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
        {"flags": ["bad"]},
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
