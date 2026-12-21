"""Resumable, member-selective access to the pinned Zenodo ZIP64 release."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import threading
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = "https://zenodo.org/api/records/15382551/files/"
SPLIT = "stratified_train_val_test_split.csv"
CHECKSUMS = {
    "metadata.csv": "1a66ac42b9a688be18debd0d95633fa1",
    SPLIT: "874612b59bbf7987f7de7edd48a30c70",
    "LICENSE.txt": "d97b8d86da83f7e51f2d3205509e4a7b",
}
HR = "hr_dataset.zip"
LR = "lr_dataset_l2a.zip"
# Total length, start of the remote ZIP64 central directory (or slightly before).
ARCHIVES = {HR: (40829062202, 40826292000), LR: (25493197186, 25431158090)}
_local = threading.local()


def digest(path, algorithm="sha256"):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def fetch(name, span=None):
    if not hasattr(_local, "http"):
        _local.http = requests.Session()
    headers = {"Accept-Encoding": "identity"}
    if span is not None:
        start, end = span  # exclusive end
        headers["Range"] = f"bytes={start}-{end-1}"
    for attempt in range(12):
        delay = min(90, 2**attempt) + random.random()
        try:
            with _local.http.get(
                BASE + name + "/content",
                headers=headers,
                timeout=(20, 120),
                stream=True,
            ) as resp:
                if resp.status_code == 429:
                    delay = max(delay, int(resp.headers.get("Retry-After", "60")))
                resp.raise_for_status()
                if span is not None and (
                    resp.status_code != 206
                    or resp.headers.get("Content-Range")
                    != f"bytes {start}-{end-1}/{ARCHIVES[name][0]}"
                ):
                    raise IOError(
                        f"invalid byte range for {name}: {resp.headers.get('Content-Range')}"
                    )
                data = resp.content
                if span is not None and len(data) != end - start:
                    raise IOError("short response")
                return data
        except (OSError, requests.RequestException) as exc:
            if attempt == 11:
                raise
            if attempt >= 2:
                print(f"retry {name} {span} in {delay:.1f}s: {exc}", flush=True)
            time.sleep(delay)


def atomic_bytes(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def tables(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for name, md5 in CHECKSUMS.items():
        path = cache / name
        if not path.is_file() or digest(path, "md5") != md5:
            data = fetch(name)
            if hashlib.md5(data).hexdigest() != md5:
                raise IOError(f"incorrect MD5 for {name}")
            atomic_bytes(path, data)


def catalogue(cache):
    splits = defaultdict(list)
    scenes = defaultdict(list)
    with (cache / SPLIT).open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            splits[row["tile"]].append(row["split"])
    with (cache / "metadata.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for k in ("n", "delta", "LCCS", "SMOD"):
                r[k] = int(float(r[k])) if r[k] else None
            for k in ("area", "cloud_cover", "lon", "lat"):
                r[k] = float(r[k])
            r["bounds"] = json.loads(r["bounds"])
            scenes[r["tile"]].append(r)
    for name, rows in scenes.items():
        rows.sort(key=lambda r: r["n"])
        labels = splits[name]
        for r in rows:
            r["source_splits"] = labels
            r["split"] = labels[0] if len(set(labels)) == 1 else "unassigned"
    return dict(scenes)


def ids(scenes, limit=None):
    """Fixed shuffle stratified by source and IPCC class for a diverse prefix."""
    groups = defaultdict(list)
    for name in sorted(scenes):
        r = scenes[name][0]
        groups[r["source"], r["IPCC Class"]].append(name)
    rng = random.Random(42)
    for values in groups.values():
        rng.shuffle(values)
    keys = sorted(groups)
    result = []
    while keys:
        rng.shuffle(keys)
        for k in keys:
            result.append(groups[k].pop())
        keys = [k for k in keys if groups[k]]
    return result[:limit]


class Slice(io.BytesIO):
    """Map a memory-resident byte range onto its original ZIP64 offsets."""

    def __init__(self, data, start):
        super().__init__(data)
        self.start = start

    def tell(self):
        return super().tell() + self.start

    def seek(self, offset, whence=0):
        return (
            super().seek(offset - self.start if whence == 0 else offset, whence)
            + self.start
        )


def index(cache, name):
    size, start = ARCHIVES[name]
    path = cache / (name + ".index")
    if not path.exists() or path.stat().st_size != size - start:
        atomic_bytes(path, fetch(name, (start, size)))
    grouped = defaultdict(list)
    with zipfile.ZipFile(Slice(path.read_bytes(), start)) as z:
        for member in z.infolist():
            if member.is_dir() or (
                name == HR and not member.filename.endswith("_ps.tiff")
            ):
                continue
            grouped[member.filename.split("/")[1]].append(member)
    return grouped


def key(tile):
    # Safe, stable names even on case-insensitive filesystems.
    return hashlib.sha256(tile.encode()).hexdigest()[:20]


def cache_path(cache, tile, archive):
    return (
        cache
        / ("spot" if archive == HR else "s2")
        / (key(tile) + (".tif" if archive == HR else ".zip"))
    )


def read_members(archive, members):
    """Download a contiguous tile, checking each member against its original CRC."""
    start = min(m.header_offset for m in members)
    end = max(
        m.header_offset + m.compress_size + len(m.filename.encode()) + 256
        for m in members
    )
    if end - start > 64 * 1024**2:
        raise ValueError(f"unusually large or fragmented tile at offset {start}")
    span = Slice(fetch(archive, (start, end)), start)
    # A ZipFile opened in read mode can read ZipInfo objects from the parent index.
    with zipfile.ZipFile(io.BytesIO(b"PK\x05\x06" + bytes(18))) as z:
        z.fp = span
        for member in members:
            yield member.filename, z.read(member)


def download_tile(cache, tile, archive, members):
    path = cache_path(cache, tile, archive)
    if path.exists():
        if archive == LR:
            if zipfile.is_zipfile(path):
                return 0
        elif path.stat().st_size == members[0].file_size:
            import zlib

            if zlib.crc32(path.read_bytes()) == members[0].CRC:
                return 0
    stream = read_members(archive, members)
    if archive == HR:
        [(name, data)] = stream
        atomic_bytes(path, data)
    else:
        tmp = path.with_suffix(".part")
        with zipfile.ZipFile(
            tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
        ) as out:
            for name, data in stream:
                out.writestr(name, data)
        tmp.replace(path)
    return sum(m.compress_size for m in members)


def download(root, limit=None, workers=8, archives=(HR, LR)):
    cache = Path(root) / "cache"
    tables(cache)
    scenes = catalogue(cache)
    tiles = ids(scenes, limit)
    for d in ("spot", "s2"):
        (cache / d).mkdir(exist_ok=True)
    start = time.monotonic()
    indexes = {a: index(cache, a) for a in archives}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {
            pool.submit(download_tile, cache, tile, a, idx[tile]): (tile, a)
            for tile in tiles
            for a, idx in indexes.items()
        }
        count = total = 0
        errors = []
        for future in as_completed(tasks):
            try:
                total += future.result()
            except Exception as e:
                errors.append(tasks[future])
                print("failed", tasks[future], repr(e), flush=True)
            count += 1
            if count % 16 == 0 or count == len(tasks) or count == 1:
                print(
                    f"{count}/{len(tasks)} assets, {total/1e9:.2f} GB at {total/1e6/(time.monotonic()-start):.2f} MB/s, {len(errors)} failures",
                    flush=True,
                )
    if errors:
        raise IOError(f"{len(errors)} failed downloads. Re-run to retry: {errors[:5]}")
