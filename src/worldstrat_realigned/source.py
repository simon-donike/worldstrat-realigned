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
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = "https://zenodo.org/api/records/15382551/files/"
SPLIT = "stratified_train_val_test_split.csv"
# Published metadata.parquet IDs, in the release's stratified pilot order.
RELEASE_IDS = tuple(
    Path(__file__).with_name("scene_ids.txt").read_text("utf-8").splitlines()
)
RELEASE_SIZE = len(RELEASE_IDS)
CHECKSUMS = {
    "metadata.csv": "1a66ac42b9a688be18debd0d95633fa1",
    SPLIT: "874612b59bbf7987f7de7edd48a30c70",
    "LICENSE.txt": "d97b8d86da83f7e51f2d3205509e4a7b",
}
HR = "hr_dataset.zip"
LR = "lr_dataset_l2a.zip"
# Total length, start of the remote ZIP64 central directory (or slightly before).
ARCHIVES = {HR: (40829062202, 40826292000), LR: (25493197186, 25431158090)}
# Digests of the exact directory byte ranges in the pinned v1.1 release.
INDEX_SHA256 = {
    HR: "f040ff6b44c3e3df5bb0e0ea7f90d4c549b49c4f995837906953b19241a1deac",
    LR: "51e5835aba9f8f892909eb39130245749b2ce7eb9e06480736929e8be4974477",
}
_local = threading.local()
_request_lock = threading.Lock()
_next_request = 0.0


def _pace():
    """Space requests across workers, including retries, to avoid bursts."""
    global _next_request
    while True:
        with _request_lock:
            now = time.monotonic()
            wait = _next_request - now
            if wait <= 0:
                _next_request = now + 0.55
                return
        time.sleep(wait)


def _pause_requests(seconds):
    global _next_request
    with _request_lock:
        _next_request = max(_next_request, time.monotonic() + seconds)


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
            _pace()
            with _local.http.get(
                BASE + name + "/content",
                headers=headers,
                timeout=(20, 120),
                stream=True,
            ) as resp:
                if resp.status_code == 429:
                    retry = resp.headers.get("Retry-After", "60")
                    delay = max(delay, int(retry) if retry.isdigit() else 60)
                    _pause_requests(delay)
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


def split_fields(labels):
    """Keep the original rows, including repeats. Never pick a side in a conflict."""
    labels = list(labels)
    if not any(labels):
        split, status = "unknown", "missing"
    elif len(set(labels)) > 1:
        split, status = "unknown", "conflict"
    else:
        split = labels[0]
        status = "unknown" if split == "unknown" else "assigned"
    return dict(split=split, split_status=status, source_splits=labels)


def split_table(cache):
    splits = defaultdict(list)
    with (cache / SPLIT).open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            splits[row["tile"]].append(row["split"])
    return splits


def catalogue(cache):
    splits = split_table(cache)
    scenes = defaultdict(list)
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
        fields = split_fields(splits[name])
        for r in rows:
            r.update(fields)
    return dict(scenes)


def ids(scenes, limit=None):
    """Select the published scenes, or a reproducible prefix for a pilot."""
    if limit is not None and not 1 <= limit <= RELEASE_SIZE:
        raise ValueError(f"limit must be between 1 and {RELEASE_SIZE}")
    selected = RELEASE_IDS[:limit]
    for tile in selected:
        if tile not in scenes:
            raise ValueError(
                f"Published scene {tile} missing from WorldStrat catalogue"
            )
    return list(selected)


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


def index(cache, name, suffixes=("_ps.tiff",), *, offline=False):
    size, start = ARCHIVES[name]
    path = cache / (name + ".index")
    if (
        not path.exists()
        or path.stat().st_size != size - start
        or digest(path) != INDEX_SHA256[name]
    ):
        if offline:
            raise FileNotFoundError(f"Missing or incomplete source index: {path}")
        data = fetch(name, (start, size))
        if hashlib.sha256(data).hexdigest() != INDEX_SHA256[name]:
            raise IOError(f"Unexpected central directory for {name}")
        atomic_bytes(path, data)
    grouped = defaultdict(list)
    with zipfile.ZipFile(Slice(path.read_bytes(), start)) as z:
        for member in z.infolist():
            if member.is_dir() or (
                name == HR and not member.filename.endswith(suffixes)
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
    span = Slice(fetch(archive, (start, min(end, ARCHIVES[archive][0]))), start)
    # A ZipFile opened in read mode can read ZipInfo objects from the parent index.
    with zipfile.ZipFile(io.BytesIO(b"PK\x05\x06" + bytes(18))) as z:
        z.fp = span
        for member in members:
            yield member.filename, z.read(member)


def valid_tiff(path, member):
    return (
        path.is_file()
        and path.stat().st_size == member.file_size
        and zlib.crc32(path.read_bytes()) == member.CRC
    )


def valid_zip(path, members):
    """Check all cached member contents and names against the upstream index."""
    try:
        with zipfile.ZipFile(path) as z:
            return (
                len(z.infolist()) == len(members)
                and all(
                    (z.getinfo(m.filename).CRC, z.getinfo(m.filename).file_size)
                    == (m.CRC, m.file_size)
                    for m in members
                )
                and z.testzip() is None
            )
    except (OSError, KeyError, zipfile.BadZipFile, zlib.error, EOFError):
        return False


def native_path(cache, tile, product):
    if product not in ("pan", "rgbn"):
        raise ValueError(f"Unexpected native SPOT product: {product}")
    return cache / product / (key(tile) + ".tif")


def _pending(cache, tiles, archive, products):
    """Yield every missing local file and its original member list."""
    if archive == LR:
        grouped = index(cache, LR)
        for tile in tiles:
            path = cache_path(cache, tile, LR)
            members = grouped[tile]
            if not members:
                raise ValueError(f"No L2A files indexed for {tile}")
            if not valid_zip(path, members):
                yield path, members
    else:
        grouped = index(cache, HR, tuple(f"_{p}.tiff" for p in products))
        for tile in tiles:
            members = {m.filename: m for m in grouped[tile]}
            for product in products:
                m = members[f"hr_dataset/{tile}/{tile}_{product}.tiff"]
                path = (
                    cache_path(cache, tile, HR)
                    if product == "ps"
                    else native_path(cache, tile, product)
                )
                if not valid_tiff(path, m):
                    yield path, [m]


def _batches(pending, max_bytes=24 * 1024**2):
    """Merge contiguous ranges, never bridging a full preview or cached asset."""
    batch = []
    first = end = 0
    for path, members in sorted(pending, key=lambda a: a[1][0].header_offset):
        start = members[0].header_offset
        last = members[-1]
        stop = last.header_offset + last.compress_size
        if batch and (start - end > 1024 or stop - first > max_bytes):
            yield batch
            batch = []
        if not batch:
            first = start
        batch.append((path, members))
        end = stop
    if batch:
        yield batch


def _download_batch(archive, batch):
    members = [m for _, files in batch for m in files]
    stream = read_members(archive, members)
    for path, files in batch:
        if archive == HR:
            if len(files) != 1:
                raise ValueError("Expected one SPOT TIFF per output")
            _, data = next(stream)
            atomic_bytes(path, data)
        else:
            tmp = path.with_suffix(".zip.part")
            with zipfile.ZipFile(
                tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
            ) as out:
                for _ in files:
                    name, data = next(stream)
                    out.writestr(name, data)
            tmp.replace(path)
    return sum(m.compress_size for m in members)


def download(root, limit=None, workers=8, *, include_native=False, native_only=False):
    cache = Path(root) / "cache"
    tables(cache)
    scenes = catalogue(cache)
    tiles = ids(scenes, limit)
    if not native_only:
        from . import worldcover

        worldcover.download(cache, (scenes[t][0] for t in tiles), workers)
    products = [] if native_only else ["ps"]
    if native_only or include_native:
        products.extend(["pan", "rgbn"])
    for d in ("spot", "s2", "pan", "rgbn"):
        (cache / d).mkdir(exist_ok=True)
    jobs = []
    for archive in ([HR] if native_only else [HR, LR]):
        for batch in _batches(_pending(cache, tiles, archive, products)):
            # The two archives share tile order. Interleave them so a following
            # build can start processing as soon as both inputs are available.
            position = batch[0][1][0].header_offset / ARCHIVES[archive][0]
            jobs.append((position, archive, batch))
    print(f"{len(jobs)} byte ranges needed for {len(tiles)} scenes.", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {
            pool.submit(_download_batch, archive, batch): (
                archive,
                batch[0][1][0].filename,
            )
            for _, archive, batch in sorted(jobs, key=lambda job: job[0])
        }
        _progress(tasks, "ranges")
    print(f"Requested source files ready for {len(tiles)} scenes.", flush=True)


def _progress(tasks, unit):
    start = time.monotonic()
    total = 0
    errors = []
    for count, future in enumerate(as_completed(tasks), 1):
        try:
            total += future.result()
        except Exception as e:
            errors.append(tasks[future])
            print("failed", tasks[future], repr(e), flush=True)
        if count % 16 == 0 or count == len(tasks) or count == 1:
            print(
                f"{count}/{len(tasks)} {unit}, {total/1e9:.2f} GB at {total/1e6/(time.monotonic()-start):.2f} MB/s, {len(errors)} failures",
                flush=True,
            )
    if errors:
        raise IOError(f"{len(errors)} failed downloads. Re-run to retry: {errors[:5]}")
