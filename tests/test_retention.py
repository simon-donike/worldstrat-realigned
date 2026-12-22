import csv

from worldstrat_realigned.retention import write_retention


def test_retention_curve_has_exact_cutoffs_and_split_counts(tmp_path):
    rows = [
        {"quality_score": 1.0, "split": "train"},
        {"quality_score": 0.6, "split": "val"},
        {"quality_score": 0.2, "split": "test"},
        {"quality_score": None, "split": "unknown"},
    ]
    csv_path, svg_path = write_retention(rows, tmp_path)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == 101 * 5
    at_60 = {r["split"]: r for r in records if r["threshold"] == "0.60"}
    assert at_60["all"]["total"] == "4"
    assert at_60["all"]["kept"] == "2"
    assert at_60["all"]["dropped"] == "2"
    assert at_60["train"]["kept"] == "1"
    assert at_60["val"]["kept"] == "1"
    assert at_60["test"]["kept"] == "0"
    assert svg_path.read_text(encoding="utf-8").startswith("<svg ")
    assert "quality-score retention" in svg_path.read_text(encoding="utf-8").lower()


def test_retention_keeps_equal_score_and_handles_old_rows(tmp_path):
    csv_path, _ = write_retention([{"quality_pass": True, "split": "train"}], tmp_path)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    at_zero = [r for r in records if r["threshold"] == "0.00" and r["split"] == "all"][
        0
    ]
    at_one = [r for r in records if r["threshold"] == "1.00" and r["split"] == "all"][0]
    assert (at_zero["kept"], at_one["kept"]) == ("1", "0")
