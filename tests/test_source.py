"""Offline tests for the resumable WorldStrat source reader.

These tests build tiny ZIP archives in memory.  They exercise the same range
and CRC paths as the Zenodo ZIP64 release without contacting the network.
"""

from __future__ import annotations

import io
import hashlib
import zipfile
from pathlib import Path

import pytest

from worldstrat_realigned import source


def test_published_scene_selection_and_pilots():
    # SHA-256 of the public v1.1.0 metadata.parquet ID column, one ID per line.
    scenes = dict.fromkeys(reversed(source.RELEASE_IDS))
    scenes["extra"] = []
    selected = source.ids(scenes)
    assert len(set(selected)) == len(selected) == 3903
    digest = hashlib.sha256(("\n".join(selected) + "\n").encode()).hexdigest()
    assert digest == "6b0d7c98044786cc4dc90b2dfd93c32196636f57f9981b7aa5245b9122af7417"
    assert source.ids(scenes, 64) == selected[:64]
    with pytest.raises(ValueError, match="limit"):
        source.ids(scenes, len(selected) + 1)
    del scenes[selected[-1]]
    with pytest.raises(ValueError, match="missing"):
        source.ids(scenes)


def _archive() -> tuple[bytes, dict[str, zipfile.ZipInfo]]:
    payloads = {
        "hr_dataset/tile-a/tile-a_pan.tiff": b"PAN-A\x00" * 19,
        "hr_dataset/tile-a/tile-a_ps.tiff": b"PS-A" * 31,
        "hr_dataset/tile-a/tile-a_rgbn.tiff": b"RGBN-A" * 23,
        "hr_dataset/tile-b/tile-b_pan.tiff": b"PAN-B" * 17,
        "hr_dataset/tile-b/tile-b_ps.tiff": b"PS-B" * 37,
        "hr_dataset/tile-b/tile-b_rgbn.tiff": b"RGBN-B" * 29,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in payloads.items():
            archive.writestr(name, payload)
    raw = buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = {item.filename: item for item in archive.infolist()}
    return raw, infos


def _range_fetch(raw: bytes, expected=source.HR):
    def fetch(name, span=None):
        assert name == expected
        if span is None:
            return raw
        start, end = span
        return raw[start:end]

    return fetch


def test_range_members_preserve_original_bytes_and_crc(monkeypatch):
    raw, infos = _archive()
    monkeypatch.setattr(source, "fetch", _range_fetch(raw))
    member = infos["hr_dataset/tile-a/tile-a_ps.tiff"]
    result = list(source.read_members(source.HR, [member]))
    assert result == [(member.filename, b"PS-A" * 31)]
    assert member.CRC == zipfile.crc32(result[0][1])


def test_corrupt_member_is_rejected_by_upstream_crc(monkeypatch):
    raw, infos = _archive()
    member = infos["hr_dataset/tile-a/tile-a_ps.tiff"]
    start = member.header_offset
    # Alter a byte in the compressed member while retaining the ZIP structure.
    corrupt = bytearray(raw)
    corrupt[start + len(member.filename) + 32] ^= 0x7F
    monkeypatch.setattr(source, "fetch", _range_fetch(bytes(corrupt)))
    with pytest.raises((zipfile.BadZipFile, EOFError, RuntimeError)):
        list(source.read_members(source.HR, [member]))


def test_native_batches_keep_files_from_adjacent_tiles_distinct(monkeypatch, tmp_path):
    raw, infos = _archive()
    monkeypatch.setattr(source, "fetch", _range_fetch(raw))
    monkeypatch.setattr(
        source,
        "index",
        lambda *args: {
            tile: [m for name, m in infos.items() if f"/{tile}/" in name]
            for tile in ("tile-a", "tile-b")
        },
    )
    for product in ("pan", "rgbn"):
        (tmp_path / product).mkdir()

    def pending():
        return source._pending(
            tmp_path, ["tile-a", "tile-b"], source.HR, ["pan", "rgbn"]
        )

    batches = list(source._batches(pending()))
    for batch in batches:
        source._download_batch(source.HR, batch)
    assert source.native_path(tmp_path, "tile-a", "rgbn").read_bytes() == b"RGBN-A" * 23
    assert source.native_path(tmp_path, "tile-b", "pan").read_bytes() == b"PAN-B" * 17
    assert not list(pending())


def test_missing_cached_hr_is_downloaded_and_is_byte_identical(
    monkeypatch, tmp_path: Path
):
    raw, infos = _archive()
    monkeypatch.setattr(source, "fetch", _range_fetch(raw))
    monkeypatch.setattr(
        source, "ARCHIVES", {**source.ARCHIVES, source.HR: (len(raw), 0)}
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    member = infos["hr_dataset/tile-a/tile-a_ps.tiff"]
    written = source._download_batch(source.HR, [(cache / "spot.tif", [member])])
    assert written > 0
    assert (cache / "spot.tif").read_bytes() == b"PS-A" * 31


def test_corrupt_cached_hr_is_replaced(monkeypatch, tmp_path: Path):
    raw, infos = _archive()
    monkeypatch.setattr(source, "fetch", _range_fetch(raw))
    monkeypatch.setattr(
        source, "ARCHIVES", {**source.ARCHIVES, source.HR: (len(raw), 0)}
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "spot.tif").write_bytes(b"corrupt cached contents")
    member = infos["hr_dataset/tile-a/tile-a_ps.tiff"]
    source._download_batch(source.HR, [(cache / "spot.tif", [member])])
    assert (cache / "spot.tif").read_bytes() == b"PS-A" * 31


def test_index_keeps_original_pan_multispectral_and_pansharpened_members(
    monkeypatch, tmp_path: Path
):
    raw, _ = _archive()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        central_offset = archive.start_dir
    monkeypatch.setattr(source, "fetch", _range_fetch(raw))
    monkeypatch.setattr(
        source, "ARCHIVES", {**source.ARCHIVES, source.HR: (len(raw), central_offset)}
    )
    monkeypatch.setitem(
        source.INDEX_SHA256, source.HR, hashlib.sha256(raw[central_offset:]).hexdigest()
    )
    grouped = source.index(tmp_path, source.HR, ("_ps.tiff", "_pan.tiff", "_rgbn.tiff"))
    names = {item.filename for item in grouped["tile-a"]}
    assert names == {
        "hr_dataset/tile-a/tile-a_pan.tiff",
        "hr_dataset/tile-a/tile-a_rgbn.tiff",
        "hr_dataset/tile-a/tile-a_ps.tiff",
    }


def test_corrupt_cached_lr_is_retried(monkeypatch, tmp_path: Path):
    raw, infos = _archive()
    monkeypatch.setattr(source, "fetch", _range_fetch(raw, expected=source.LR))
    monkeypatch.setattr(
        source, "ARCHIVES", {**source.ARCHIVES, source.LR: (len(raw), 0)}
    )
    monkeypatch.setattr(
        source, "cache_path", lambda cache, tile, archive: Path(cache) / "lr.zip"
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    with zipfile.ZipFile(cache / "lr.zip", "w") as archive:
        archive.writestr("broken", b"old")
    member = infos["hr_dataset/tile-a/tile-a_ps.tiff"]
    monkeypatch.setattr(source, "index", lambda *args: {"tile-a": [member]})
    batch = list(source._pending(cache, ["tile-a"], source.LR, []))
    assert len(batch) == 1
    source._download_batch(source.LR, batch)
    with zipfile.ZipFile(cache / "lr.zip") as archive:
        assert archive.read(member.filename) == b"PS-A" * 31
    assert source.valid_zip(cache / "lr.zip", [member])


def test_batching_does_not_fetch_preview_gaps_or_split_a_tile(tmp_path):
    def item(name, start, size):
        m = zipfile.ZipInfo(name)
        m.header_offset = start
        m.compress_size = size
        return m

    a = (tmp_path / "a", [item("A", 0, 5000)])
    b = (tmp_path / "b", [item("B", 5200, 2000), item("C", 7300, 1000)])
    c = (tmp_path / "c", [item("D", 12000, 2000)])
    assert list(source._batches([b, c, a])) == [[a, b], [c]]
    assert list(source._batches([a, b, c], max_bytes=7200)) == [[a], [b], [c]]


def test_lr_range_is_repacked_per_tile(monkeypatch, tmp_path):
    raw, infos = _archive()
    monkeypatch.setattr(source, "fetch", _range_fetch(raw, expected=source.LR))
    files = list(infos.values())
    batch = [(tmp_path / "first.zip", files[:3]), (tmp_path / "second.zip", files[3:])]
    source._download_batch(source.LR, batch)
    for path, group in batch:
        assert source.valid_zip(path, group)
        with zipfile.ZipFile(path) as z:
            assert z.namelist() == [m.filename for m in group]
