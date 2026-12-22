"""Prepare the small, offline dataset used by the technical outcomes chart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from worldstrat_realigned.cli import DEFAULT_ROOT
from worldstrat_realigned.retention import retention_payload, write_retention
from worldstrat_realigned.report import _plot_flags

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/handbook/outcomes-data.js"

METRICS = {
    "alignment": {
        "label": "Registration residual",
        "before": "residual_initial_lr",
        "after": "residual_median_lr",
        "unit": "LR pixels",
        "digits": 3,
    },
    "angle": {
        "label": "Spectral angle",
        "before": "sam_before_deg",
        "after": "sam_deg",
        "unit": "degrees",
        "digits": 3,
    },
    "mae": {
        "label": "Area MAE",
        "before": "area_mae_before",
        "after": "area_mae_after",
        "unit": "reflectance",
        "digits": 5,
    },
}


def histogram(values: pd.Series, edges: np.ndarray) -> list[int]:
    out, _ = np.histogram(values.to_numpy(dtype=float), bins=edges)
    return out.astype(int).tolist()


def main(release: Path) -> None:
    source = release / "metadata_full.parquet"
    df = pd.read_parquet(source)
    if "quality_category" not in df:
        raise ValueError(
            "The quality handbook requires a v1.1 release. Point --release at its release folder."
        )
    records = df[["quality_score", "split"]].to_dict("records")
    write_retention(records, OUT.parent)
    payload = retention_payload(records)
    (OUT.parent / "quality-retention.js").write_text(
        "window.WORLDSTRAT_RETENTION = "
        + json.dumps(payload, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )
    _plot_flags(df, OUT.parent / "figures")
    result: dict[str, object] = {
        "n": len(df),
        "metrics": {},
        "splits": sorted(df.split.unique()),
    }
    for key, spec in METRICS.items():
        before = pd.to_numeric(df[spec["before"]], errors="coerce")
        after = pd.to_numeric(df[spec["after"]], errors="coerce")
        valid = before.notna() & after.notna()
        lo = 0.0
        pooled = pd.concat([before[valid], after[valid]], ignore_index=True)
        hi = float(np.nanpercentile(pooled, 98))
        hi = max(hi, np.finfo(float).eps)
        edges = np.linspace(lo, hi, 21)
        metric: dict[str, object] = {
            "label": spec["label"],
            "unit": spec["unit"],
            "digits": spec["digits"],
            "edges": edges.tolist(),
            "count": int(valid.sum()),
            "median_before": float(before[valid].median()),
            "median_after": float(after[valid].median()),
            "groups": {},
        }
        for split in ["all", *sorted(df.split.unique())]:
            mask = valid if split == "all" else valid & (df.split == split)
            metric["groups"][split] = {
                "count": int(mask.sum()),
                "before": histogram(before[mask], edges),
                "after": histogram(after[mask], edges),
                "median_before": float(before[mask].median()),
                "median_after": float(after[mask].median()),
                "outside_before": int((before[mask] > hi).sum()),
                "outside_after": int((after[mask] > hi).sum()),
                "range_max": hi,
            }
        result["metrics"][key] = metric
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        "window.HANDBOOK_OUTCOMES = "
        + json.dumps(result, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release",
        type=Path,
        default=DEFAULT_ROOT / "release",
        help="Release directory containing metadata_full.parquet",
    )
    args = parser.parse_args()
    main(args.release)
