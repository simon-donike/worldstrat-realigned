"""Pair columns for training and access to the complete processing records."""

import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

# Only these fields are part of the default pair index. New diagnostics go
# into the complete record automatically, including those from projection runs.
PAIR_FIELDS = (
    "id",
    "n",
    "split",
    "cross_split_overlap",
    "lr",
    "hr",
    "qa",
    "worldcover",
    "lr_width",
    "lr_height",
    "lowres_date",
    "highres_date",
    "delta_days",
    "lat",
    "lon",
    "bounds",
    "quality_pass",
    "quality_score",
    "quality_category",
    "flags",
    "clear_fraction",
    "residual_median_lr",
    "residual_median_hr",
    "residual_p90_lr",
    "sam_deg",
    "mae",
    "area_mae_after",
    "source",
    "IPCC Class",
    "LCCS class",
    "SMOD Class",
    "worldcover_majority_name",
    "worldcover_percentages_json",
    "worldcover_valid_fraction",
)


_LEGACY_PAIR_FIELDS = tuple(
    field for field in PAIR_FIELDS if field not in ("quality_category", "mae")
)


def full_path(release: Path) -> Path:
    """Earlier releases stored complete records in the default index."""
    full = release / "metadata_full.parquet"
    return full if full.is_file() else release / "metadata.parquet"


def is_slim_release(release: Path) -> bool:
    """Whether ``release`` is the intentionally minimal hosted payload.

    The local build keeps JSONL mirrors and retention curves for development.
    Hosted copies omit those files, while retaining every table, notice and
    raster needed to load and verify pairs.  Require the complete slim marker
    set so an accidentally incomplete local release still fails validation.
    """
    required = {
        "README.md",
        "LICENSE.txt",
        "NOTICE.md",
        "CITATION.cff",
        "checksums.sha256",
        "metadata.parquet",
        "metadata_full.parquet",
        "revisits.parquet",
    }
    if {p.name for p in release.iterdir() if p.is_file()} != required:
        return False

    advertised = required - {"checksums.sha256"}
    asset = re.compile(r"(?:hr|lr|masks|worldcover)/[0-9a-f]{2}/[0-9a-f]{20}\.tif")
    listed: set[str] = set()
    try:
        lines = (release / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return False
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            return False
        name = match.group(2)
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or name in listed:
            return False
        if name not in advertised and not asset.fullmatch(name):
            return False
        if not (release / path).is_file():
            return False
        listed.add(name)
    return advertised <= listed


def read_pair_indexes(release: Path) -> tuple[pa.Table, list[str]]:
    """Check both views and their JSONL mirrors before using the full rows."""
    errors = []
    slim = is_slim_release(release)

    def read(stem):
        table = pq.read_table(release / f"{stem}.parquet")
        mirror = release / f"{stem}.jsonl"
        if not mirror.is_file() and not slim:
            errors.append(f"{stem}_jsonl_missing")
        elif mirror.is_file():
            with mirror.open(encoding="utf-8") as lines:
                try:
                    if [json.loads(line) for line in lines] != table.to_pylist():
                        errors.append(f"{stem}_jsonl_mismatch")
                except (ValueError, UnicodeError):
                    errors.append(f"{stem}_jsonl_invalid")
        return table

    pairs = read("metadata")
    if not (release / "metadata_full.parquet").is_file():
        if (release / "metadata_full.jsonl").exists() or tuple(pairs.column_names) in (
            PAIR_FIELDS,
            _LEGACY_PAIR_FIELDS,
        ):
            errors.append("metadata_full_missing")
        return pairs, errors

    full = read("metadata_full")
    fields = (
        PAIR_FIELDS if "quality_category" in full.column_names else _LEGACY_PAIR_FIELDS
    )
    if not set(fields).issubset(full.column_names) or not pairs.equals(
        full.select(fields)
    ):
        errors.append("metadata_compact_mismatch")
    return full, errors
