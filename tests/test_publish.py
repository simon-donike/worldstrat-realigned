import json
from pathlib import Path

import pyarrow.parquet as pq

from worldstrat_sisr.publish import publish
from worldstrat_sisr import pipeline


def test_publish_union_and_mirror(tmp_path):
    (tmp_path / "cache" / "computed").mkdir(parents=True)
    (tmp_path / "cache" / "LICENSE.txt").write_text("license\n")
    for tile, split, extra in (
        ("a", "train", {}),
        ("b", "val", {"late_field": "kept"}),
    ):
        path = pipeline.checkpoint(tmp_path, tile)
        path.parent.mkdir(parents=True, exist_ok=True)
        pair = {
            "id": tile,
            "tile": tile,
            "split": split,
            "quality_pass": True,
            "bounds": [0, 0, 1, 1],
            **extra,
        }
        path.write_text(
            json.dumps(
                {"pair": pair, "revisits": [{"tile": tile, "n": 1, "selected": True}]}
            )
        )
    out = publish(tmp_path, ["a", "b"])
    table = pq.read_table(out)
    assert set(table.column_names) >= {
        "id",
        "late_field",
        "cross_split_overlap",
        "cross_split_overlap_ids",
    }
    assert table.num_rows == 2
    lines = (tmp_path / "release" / "metadata.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["late_field"] == "kept"
    assert (tmp_path / "release" / "revisits.parquet").exists()
    assert "cc-by-nc-4.0" in (tmp_path / "release" / "README.md").read_text()
    assert (tmp_path / "release" / "checksums.sha256").exists()


def test_publish_flags_cross_split_overlap(tmp_path):
    (tmp_path / "cache" / "computed").mkdir(parents=True)
    for tile, split, bounds in (
        ("a", "train", [0, 0, 2, 2]),
        ("b", "test", [1, 1, 3, 3]),
    ):
        p = pipeline.checkpoint(tmp_path, tile)
        p.write_text(
            json.dumps(
                {
                    "pair": {
                        "id": tile,
                        "tile": tile,
                        "split": split,
                        "bounds": bounds,
                    },
                    "revisits": [],
                }
            )
        )
    publish(tmp_path, ["a", "b"])
    rows = pq.read_table(tmp_path / "release" / "metadata.parquet").to_pylist()
    assert all(row["cross_split_overlap"] for row in rows)
