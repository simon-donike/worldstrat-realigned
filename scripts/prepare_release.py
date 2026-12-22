"""Stage the baseline for Hugging Face and Zenodo locally, without network access."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

from worldstrat_realigned import publish, source
from worldstrat_realigned.cli import DEFAULT_ROOT
from worldstrat_realigned.manifest import read_pair_indexes
from worldstrat_realigned.pipeline import VERSION

REPO = Path(__file__).resolve().parents[1]
INDEXES = (
    "metadata.parquet",
    "metadata_full.parquet",
    "revisits.parquet",
    "LICENSE.txt",
)
ASSETS = {"hr": "hr", "lr": "lr", "qa": "masks", "worldcover": "worldcover"}


def inventory(release: Path) -> tuple[dict[str, str], str]:
    """Accept only the replay-validated full baseline, never caches or other runs."""
    report = json.loads((release.parent / "reports/validation.json").read_text())
    if not report["valid"] or not report["source_replay"]:
        raise ValueError("Run worldstrat-realigned validate --replay first")
    hashes = {}
    for line in (release / "checksums.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in hashes:
            raise ValueError(f"Duplicate checksum for {name}")
        hashes[name] = digest
    if not set(INDEXES).issubset(hashes):
        raise ValueError("Missing release indexes or license in checksums.sha256")
    included = {name: hashes[name] for name in INDEXES}
    for name in INDEXES:
        if publish._sha256(release / name) != included[name]:
            raise ValueError(f"Index or license changed: {name}")
    if (
        hashlib.md5((release / "LICENSE.txt").read_bytes()).hexdigest()
        != source.CHECKSUMS["LICENSE.txt"]
    ):
        raise ValueError("Expected the unmodified WorldStrat v1.1 license")
    full, errors = read_pair_indexes(release)
    if errors:
        raise ValueError(f"Inconsistent pair indexes: {errors}")
    rows = full.to_pylist()
    revisits = pq.read_table(
        release / "revisits.parquet", columns=["tile", "n", "selected"]
    ).to_pylist()
    n = len(revisits)
    if len(rows) != 3928 or n != 62848 or any(r.get("projection_method") for r in rows):
        raise ValueError("Expected the full unprojected baseline")
    if any(str(r.get("version")) != VERSION for r in rows):
        raise ValueError(f"Expected processing version {VERSION}")
    by_tile = {}
    selected = {}
    for visit in revisits:
        tile = str(visit.get("tile", ""))
        by_tile.setdefault(tile, set()).add(visit.get("n"))
        if visit.get("selected"):
            selected.setdefault(tile, []).append(visit)
    if len(by_tile) != len(rows) or any(
        numbers != set(range(1, 17)) for numbers in by_tile.values()
    ):
        raise ValueError("Expected exactly 16 candidate visits per pair")
    if any(len(items) != 1 for items in selected.values()) or set(selected) != {
        str(row.get("tile", row["id"])) for row in rows
    }:
        raise ValueError("Expected exactly one selected visit per pair")
    for row in rows:
        tile = str(row.get("tile", row["id"]))
        visit = selected[tile][0]
        if str(row["id"]) != tile or row.get("n") != visit.get("n"):
            raise ValueError(f"Selected visit does not match pair {row['id']}")
    if len({r["id"] for r in rows}) != len(rows) or {r["id"] for r in rows} != {
        r["id"] for r in report["pair_checks"]
    }:
        raise ValueError("Pair IDs differ from the validated release")
    for row in rows:
        for key, folder in ASSETS.items():
            name = row[key]
            if not re.fullmatch(rf"{folder}/[0-9a-f]{{2}}/[0-9a-f]{{20}}\.tif", name):
                raise ValueError(f"Unexpected {key} path: {name}")
            if name in included or hashes.get(name) != row[key + "_sha256"]:
                raise ValueError(f"Missing, mismatched or duplicate asset: {name}")
            included[name] = hashes[name]
    info = json.loads((REPO / "publication/zenodo.json").read_text())
    card = publish._data_card(rows, n)
    if info.get("version_doi") and info["version"] == VERSION:
        doi = info["version_doi"]
        card = card.replace(
            "Universitat de València, OpenSR. Cite",
            f"Universitat de València, OpenSR. [Zenodo DOI {doi}](https://doi.org/{doi}). Cite",
        )
    return included, card


def write_metadata(hf: Path, hashes: dict[str, str], card: str) -> list[str]:
    """Add the citation, attribution and checksums to a verified payload."""
    (hf / "README.md").write_text(card, encoding="utf-8")
    for name in ("NOTICE.md", "CITATION.cff"):
        shutil.copyfile(REPO / name, hf / Path(name).name)
    for name in ("README.md", "NOTICE.md", "CITATION.cff"):
        hashes[name] = publish._sha256(hf / name)
    files = sorted(hashes)
    (hf / "checksums.sha256").write_text(
        "".join(f"{hashes[f]}  {f}\n" for f in files)
    )
    return files


def write_archive(hf: Path, files: list[str], deposit: Path) -> None:
    """Archive only the verified payload, excluding local Hub cache files."""
    deposit.mkdir()
    path = deposit / "worldstrat-realigned.zip"
    # GeoTIFFs are already compressed. One ZIP64 keeps their relative paths.
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as z:
        for name in [*files, "checksums.sha256"]:
            z.write(hf / name, name)
    if path.stat().st_size > 50_000_000_000:
        raise ValueError("Archive exceeds Zenodo's default quota")
    path.with_suffix(".zip.sha256").write_text(
        f"{publish._sha256(path)}  {path.name}\n"
    )


def stage(release: Path, output: Path, archive: bool) -> None:
    hashes, card = inventory(release)
    if output.exists() or output.resolve().is_relative_to(release.resolve()):
        raise ValueError("Choose a new output directory outside release/")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        hf = staging / "huggingface"
        hf.mkdir()
        for name, digest in hashes.items():
            src = release / name
            if src.resolve() != release.resolve() / name:
                raise ValueError(f"Unexpected symlink: {name}")
            dst = hf / name
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
            if publish._sha256(dst) != digest:
                raise ValueError(f"Failed integrity check: {name}")
        files = write_metadata(hf, hashes, card)
        if archive:
            write_archive(hf, files, staging / "zenodo")
        staging.rename(output)
    print(f"Prepared {len(files)+1:,} files in {output}. Nothing was uploaded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=DEFAULT_ROOT / "release")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--archive", action="store_true", help="Also write a Zenodo ZIP64 and checksum"
    )
    args = parser.parse_args()
    stage(args.release, args.output, args.archive)
