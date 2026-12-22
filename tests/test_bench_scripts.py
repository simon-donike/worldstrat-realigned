import runpy
from pathlib import Path

import pandas as pd
import pytest

from worldstrat_realigned import source

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_confirmation_uses_unseen_disjoint_areas(monkeypatch):
    cohort = runpy.run_path(str(SCRIPTS / "confirmation.py"))["cohort"]

    def tile(x, split="val"):
        return [dict(bounds=[x, 0, x + 1, 1], split=split)]

    scenes = {"train": tile(-1, "train"), **{f"early-{i}": tile(i) for i in range(64)}}
    scenes.update(
        {
            "train-hit": tile(-1.5),
            "early-hit": tile(63.8),
            "one": tile(64),
            "overlap": tile(64.5),
            "two": tile(65),
            "test": tile(66, "test"),
        }
    )
    monkeypatch.setattr(source, "ids", list)
    assert cohort(scenes, 2) == ["one", "two"]
    with pytest.raises(ValueError, match="non-overlapping"):
        cohort(scenes, 3)


def test_public_metrics_only_contain_aggregate_columns(tmp_path):
    module = runpy.run_path(str(SCRIPTS / "aggregate_results.py"))
    metrics = {name: 0.5 for name in module["COLUMNS"]}
    for kind, names, protocol in (
        ("comparisons", ["train", "factorial", "validation", "fresh"], "guarded"),
        ("benchmarks", ["consistency-train", "cubic-consistency-train"], "consistency"),
    ):
        for name in names:
            path = tmp_path / kind / name
            path.mkdir(parents=True)
            row = dict(
                metrics,
                protocol=protocol,
                tile="never publish",
                visit=99,
                lat=92,
                lon=97,
            )
            pd.DataFrame([row]).to_csv(path / "summary.csv", index=False)
    dest = tmp_path / "results"
    module["export"](tmp_path, dest)
    assert len(list(dest.glob("*.csv"))) == 6
    for csv in dest.glob("*.csv"):
        assert not {"lat", "lon", "tile", "visit"} & set(pd.read_csv(csv))
