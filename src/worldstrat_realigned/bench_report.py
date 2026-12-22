"""Paired statistics for experimental WorldStrat alignment grids."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CONTROL = "fixed/area/affine/none"
VISIT_POLICY = "baseline, all 16 visits, full scene"
DETAIL_REFERENCE = "uncalibrated WorldStrat pansharpened SPOT under the candidate warp"
SCORES = (
    "mae",
    "psf_mae",
    "rmse",
    "p95_abs",
    "sam_deg",
    "edge_ncc",
    "shift_lr",
    "detail_cosine",
    "detail_ratio",
    "fit_mae",
    "tune_mae",
    "clipped",
    "mae_red",
    "mae_green",
    "mae_blue",
    "mae_nir",
)


def paired(values, base):
    """Paired differences on common scenes with a deterministic tile bootstrap."""
    x = (values - base).dropna().to_numpy(dtype=float)
    if not len(x):
        return {"paired": 0}
    rng = np.random.default_rng(42)
    boot = np.median(x[rng.integers(0, len(x), size=(1000, len(x)))], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "paired": len(x),
        "median_delta": np.median(x),
        "lower": lo,
        "upper": hi,
        "win_fraction": np.mean(x < 0),
    }


def geometry_scope(variant, protocol):
    matcher = variant.split("/")[0].split("+")[-1]
    if matcher in ("bounds", "original"):
        return "published bounds"
    if matcher in ("fixed", "stored"):
        return "baseline, full scene"
    return "fit blocks" if protocol == "guarded" else "full scene"


def summarize(rows, out):
    out = Path(out)
    table = pd.DataFrame(rows)
    if table.duplicated(["tile", "variant"]).any():
        raise ValueError("Duplicate tile and variant")
    spec = out / "config.json"
    config = json.loads(spec.read_text()) if spec.exists() else {}
    protocol = "consistency" if config.get("consistency") else "guarded"
    if "protocol" in table:
        protocols = set(table.protocol.dropna())
        if not spec.exists() and len(protocols) == 1:
            protocol = next(iter(protocols))
        if protocols - {protocol}:
            raise ValueError("Cannot pool different benchmark protocols")
    meta = dict(
        protocol=protocol,
        baseline_digest=config.get("baseline_digest"),
        visit_policy=VISIT_POLICY,
        detail_reference=DETAIL_REFERENCE,
    )
    table = table.assign(**meta)
    table["geometry_scope"] = table.variant.map(
        lambda variant: geometry_scope(variant, protocol)
    )
    table.to_parquet(out / "measurements.parquet", index=False, compression="zstd")
    failures = table[table.status != "ok"]
    if len(failures):
        failures.groupby(["variant", "reason"]).size().rename("count").to_csv(
            out / "failures.csv"
        )
    accepted = table[table.status == "ok"].copy()
    if accepted.empty or CONTROL not in set(accepted.variant):
        raise RuntimeError(
            f"No valid matched affine control. Inspect {out}/measurements.parquet"
        )
    base = accepted[accepted.variant == CONTROL].set_index("tile")
    summaries = []
    for name, all_rows in table.groupby("variant", sort=True):
        group = all_rows[all_rows.status == "ok"].set_index("tile")
        row = dict(
            variant=name,
            attempted=len(all_rows),
            ok=len(group),
            geometry_scope=geometry_scope(name, protocol),
            **meta,
        )
        for key in SCORES:
            values = group[key].dropna() if key in group else pd.Series(dtype=float)
            row[key] = values.median() if len(values) else None
            if key in ("mae", "sam_deg", "shift_lr", "psf_mae", "edge_ncc"):
                row[key + "_n"] = len(values)
                sign = -1 if key == "edge_ncc" else 1
                info = paired(sign * values, sign * base[key])
                row.update({key + "_" + k: v for k, v in info.items()})
        summaries.append(row)
    summary = pd.DataFrame(summaries).sort_values(
        ["ok", "mae"], ascending=[False, True]
    )
    summary.to_csv(out / "summary.csv", index=False)
    if protocol == "consistency":
        print("IN-SAMPLE only. The correction has access to the scoring pixels.")
        print(
            summary[["variant", "ok", "mae", "sam_deg", "detail_cosine"]]
            .round(5)
            .to_string(index=False)
        )
        return summary
    # This optional policy chooses a different variant for each scene using
    # tuning MAE. Exclude the stored pipeline, which already saw these pixels.
    pool = accepted[~accepted.variant.isin(["original", "stored"])].sort_values(
        ["tile", "tune_mae", "variant"]
    )
    picks = pool.drop_duplicates("tile")
    picks.to_parquet(out / "selected_on_tune.parquet", index=False)
    print(
        summary[["variant", "ok", "mae", "sam_deg", "shift_lr", "detail_cosine"]]
        .round(5)
        .to_string(index=False)
    )
    print(
        "Selected on tuning blocks:",
        len(picks),
        "scenes, median test MAE",
        picks.mae.median(),
    )
    return summary


def collect(directory):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    from .source import key

    rows = []
    for tile in config["tiles"]:
        rows.extend(
            json.loads((directory / "scenes" / (key(tile) + ".json")).read_text())
        )
    return rows
