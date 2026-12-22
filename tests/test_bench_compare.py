import json

import pandas as pd
import pytest

from worldstrat_realigned import bench_compare as compare, bench_report as report


def grid(path, rotation):
    path.mkdir()
    config = dict(
        tiles=["a", "b"],
        baseline_digest="root",
        rotation=rotation,
        methods=[report.CONTROL.split("/"), ["other"]],
    )
    (path / "config.json").write_text(json.dumps(config))
    rows = []
    for tile in config["tiles"]:
        for variant in ["original", "stored", report.CONTROL, "other"]:
            row = dict(
                tile=tile,
                visit=1,
                lr_sha256="hash",
                variant=variant,
                status="ok",
                **{s: 0.1 for s in report.SCORES},
            )
            if variant == "other":
                row["tune_mae"] = 0.03 if rotation == 0 else 0.4
                row["mae"] = 0.3 if rotation == 0 else 0.02
                if tile == "b" and rotation == 1:
                    row["status"] = "failed"
            rows.append(row)
    pd.DataFrame(rows).to_parquet(path / "measurements.parquet")
    return path


def test_select_before_averaging_and_require_complete_folds(tmp_path):
    a = grid(tmp_path / "a", 0)
    b = grid(tmp_path / "b", 1)
    data, digest = compare.merge([a, b, a])
    assert len(data) == 16
    summary, scenes, picks = compare.compare(data, digest)
    s = summary.set_index("variant")
    assert s.loc["other", "ok"] == 1
    assert s.loc[compare.POLICY, "ok"] == 2
    assert s.loc[compare.POLICY, "mae"] == pytest.approx(0.2)
    assert len(picks) == 4
    assert len(scenes) == 9


def test_mixed_protocols_observations_and_baselines_rejected(tmp_path):
    a = grid(tmp_path / "a", 0)
    b = grid(tmp_path / "b", 1)
    spec = b / "config.json"
    cfg = json.loads(spec.read_text())
    for delta, match in [
        ({"consistency": True}, "in-sample"),
        ({"baseline_digest": "changed"}, "baseline"),
    ]:
        spec.write_text(json.dumps({**cfg, **delta}))
        with pytest.raises(ValueError, match=match):
            compare.merge([a, b])
    spec.write_text(json.dumps(cfg))
    f = b / "measurements.parquet"
    pd.read_parquet(f).assign(visit=2).to_parquet(f)
    with pytest.raises(ValueError, match="observations"):
        compare.merge([a, b])
