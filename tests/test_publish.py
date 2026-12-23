import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from worldstrat_realigned import pipeline
from worldstrat_realigned.manifest import PAIR_FIELDS, read_pair_indexes
from worldstrat_realigned.publish import _data_card, publish


def test_zenodo_doi_is_specific_to_the_published_version():
    doi = "https://doi.org/10.5281/zenodo.25525586"
    released = {"split": "train", "version": "1.1.0"}
    future = {"split": "train", "version": "1.2.0"}
    assert doi in _data_card([released], 16)
    assert doi not in _data_card([future], 16)
    assert doi not in _data_card([released, future], 32)
    assert doi not in _data_card([{"split": "train"}], 16)


def test_default_fields_match_the_public_reference():
    page = (
        Path(__file__).parents[1] / "docs" / "handbook" / "manifest.html"
    ).read_text()
    default = page.split('id="default-fields"', 1)[1].split("</details>", 1)[0]
    assert re.findall(r"<code>([^<]+)</code>", default) == list(PAIR_FIELDS)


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
    release = tmp_path / "release"
    assert out == release / "metadata.parquet"
    compact = pq.read_table(out)
    assert compact.column_names == list(PAIR_FIELDS)
    assert compact.shape == (2, 34)
    assert "late_field" not in compact.column_names
    assert "cross_split_overlap_ids" not in compact.column_names
    full, errors = read_pair_indexes(release)
    assert not errors
    assert full.select(PAIR_FIELDS).equals(compact)
    assert full["late_field"].to_pylist() == [None, "kept"]
    assert full["cross_split_overlap_ids"].to_pylist() == [["b"], ["a"]]
    checksums = (release / "checksums.sha256").read_text()
    for stem, table in (("metadata", compact), ("metadata_full", full)):
        lines = (release / f"{stem}.jsonl").read_text().splitlines()
        assert [json.loads(line) for line in lines] == table.to_pylist()
        assert f"  {stem}.parquet\n" in checksums
        assert f"  {stem}.jsonl\n" in checksums
    for suffix in ("svg", "csv"):
        assert f"  quality-retention.{suffix}\n" in checksums
    assert compact["quality_category"].to_pylist() == ["review", "review"]
    assert pq.read_table(release / "revisits.parquet")[
        "quality_category"
    ].to_pylist() == ["review", "review"]
    card = (release / "README.md").read_text()
    intro = card.split("# WorldStrat Realigned\n\n", 1)[1].split("\n\n", 1)[0]
    assert "independent derivative of [WorldStrat v1.1]" in intro
    images = re.findall(
        r"!\[[^\]]+\]\(https://raw\.githubusercontent\.com/simon-donike/"
        r"worldstrat-realigned/[0-9a-f]{40}/(docs/handbook/figures/[^)]+)\)",
        card,
    )
    assert len(set(images)) >= 2
    assert all((Path(__file__).parents[1] / path).is_file() for path in images)
    citation = card.split("## Citation\n", 1)[1].split("\n## ", 1)[0]
    for term in (
        "cite both",
        "Donike",
        "Cornebise",
        "Oršolić",
        "Kalaitzis",
        "10.5281/zenodo.15382551",
        "10.52202/068431-1884",
    ):
        assert term in citation
    assert "cc-by-nc-4.0" in card
    assert re.findall(
        r"config_name: (\w+)\s+(?:default: true\s+)?data_files:\s+- split: (\w+)\s+path: (\S+)",
        card,
    ) == [
        ("pairs", "scenes", "metadata.parquet"),
        ("pairs_full", "scenes", "metadata_full.parquet"),
        ("revisits", "visits", "revisits.parquet"),
    ]
    assert "| `train` | 1 | 0 | 0 |" in card
    assert "| `val` | 1 | 0 | 0 |" in card
    assert "| **Total** | **2** | **0** | **0** |" in card
    for notice in (
        "© Airbus DS 2013–2021",
        "© Simon Donike",
        "Contains modified",
        "© ESA WorldCover project 2021",
        "https://creativecommons.org/licenses/by/4.0/",
        "https://creativecommons.org/licenses/by-nc/4.0/",
        "LICENSE.txt",
        "NOTICE.md",
        "without warranties",
        "sensitive locations",
        "cross_split_overlap == False",
    ):
        assert notice in card


def test_pair_index_consistency(tmp_path):
    for tile in ("a", "b"):
        path = pipeline.checkpoint(tmp_path, tile)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"pair": {"id": tile}, "revisits": []}))
    out = publish(tmp_path, ["a", "b"])
    release = out.parent
    compact = pq.read_table(out)
    # Even consistent edits to both compact files must match the full rows.
    reordered = compact.take([1, 0])
    pq.write_table(reordered, out)
    (release / "metadata.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in reordered.to_pylist())
    )
    assert read_pair_indexes(release)[1] == ["metadata_compact_mismatch"]
    (release / "metadata_full.jsonl").write_text("{}\n")
    assert "metadata_full_jsonl_mismatch" in read_pair_indexes(release)[1]
    (release / "metadata_full.parquet").unlink()
    assert "metadata_full_missing" in read_pair_indexes(release)[1]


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
