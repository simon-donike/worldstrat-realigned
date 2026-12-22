"""Small offline regression tests for dataset packaging and the two mirrors."""

import hashlib
import zipfile

import pytest

from scripts import prepare_release


def test_staged_products_match_and_exclude_unlisted_files(tmp_path, monkeypatch):
    release = tmp_path / "release"
    release.mkdir()
    example = "hr/01/0123456789abcdef0123.tif"
    image = release / example
    image.parent.mkdir(parents=True)
    image.write_bytes(b"fixture")
    (release / "scratch.log").write_text("never publish")
    for name in (*prepare_release.INDEXES, "metadata.jsonl", "metadata_full.jsonl",
                 "quality-retention.csv", "quality-retention.svg"):
        (release / name).write_bytes(name.encode())
    inventory = {
        name: hashlib.sha256((release / name).read_bytes()).hexdigest()
        for name in [example, *prepare_release.INDEXES]
    }
    monkeypatch.setattr(
        prepare_release, "inventory", lambda folder: (inventory, "card")
    )
    out = tmp_path / "candidate"
    prepare_release.stage(release, out, archive=True)
    hf = out / "huggingface"
    archive = out / "zenodo/worldstrat-realigned.zip"
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {
            example,
            "metadata.parquet",
            "metadata_full.parquet",
            "revisits.parquet",
            "LICENSE.txt",
            "NOTICE.md",
            "CITATION.cff",
            "README.md",
            "checksums.sha256",
        }
        for name in z.namelist():
            assert z.read(name) == (hf / name).read_bytes()
        for line in z.read("checksums.sha256").decode().splitlines():
            checksum, name = line.split("  ", 1)
            assert hashlib.sha256(z.read(name)).hexdigest() == checksum
    with pytest.raises(ValueError, match="new output"):
        prepare_release.stage(release, out, archive=False)


def test_failed_copy_never_promotes_partial_release(tmp_path, monkeypatch):
    release = tmp_path / "release"
    release.mkdir()
    (release / "metadata.parquet").write_bytes(b"changed")
    monkeypatch.setattr(
        prepare_release,
        "inventory",
        lambda folder: ({"metadata.parquet": "wrong hash"}, "card"),
    )
    out = tmp_path / "candidate"
    with pytest.raises(ValueError, match="integrity check"):
        prepare_release.stage(release, out, archive=False)
    assert not out.exists()


def test_staging_needs_source_replay(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/validation.json").write_text(
        '{"valid":true,"source_replay":false}'
    )
    with pytest.raises(ValueError, match="validate --replay"):
        prepare_release.inventory(tmp_path / "release")
