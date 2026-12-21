"""Compare guarded benchmark runs on the same scenes, including rotated folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import bench_report as report
from .cli import DEFAULT_ROOT, run_root

KEY = ["rotation", "tile", "variant"]
POLICY = "selected_on_tune"


def merge(paths):
    """Deduplicate controls, rejecting mixed visits, protocols and partial grids."""
    tables = []
    digest = None
    for path in paths:
        cfg = json.loads((path / "config.json").read_text())
        if cfg.get("consistency"):
            raise ValueError(f"{path.name}: in-sample results are separate diagnostics")
        if digest is not None and digest != cfg["baseline_digest"]:
            raise ValueError("Runs must have identical scenes and baseline checkpoints")
        digest = cfg["baseline_digest"]
        rows = pd.read_parquet(path / "measurements.parquet")
        r = cfg.get("rotation", 0)
        if "protocol" in rows and set(rows.protocol) != {"guarded"}:
            raise ValueError("Only guarded runs can be compared")
        if "rotation" in rows and set(rows.rotation.dropna()) - {r}:
            raise ValueError("Inconsistent spatial rotation")
        rows["rotation"] = r
        variants = {"original", "stored", *("/".join(m) for m in cfg["methods"])}
        if (
            set(rows.tile) != set(cfg["tiles"])
            or set(rows.variant) != variants
            or len(rows) != len(variants) * len(cfg["tiles"])
            or rows.duplicated(KEY).any()
        ):
            raise ValueError(f"{path.name}: incomplete grid")
        tables.append(rows)
    data = pd.concat(tables, ignore_index=True)
    if (data.groupby("tile")[["lr_sha256", "visit"]].nunique() != 1).any().any():
        raise ValueError("Mismatched Sentinel-2 observations")
    same = data[data.duplicated(KEY, keep=False)].groupby(KEY)
    if (same.status.nunique() != 1).any():
        raise ValueError("Duplicate variants with inconsistent failures")
    # Optional OpenSR runs can use a different numerical stack. Allow small
    # differences in repeated control scores, but flag actual changes.
    for name in ("mae", "tune_mae"):
        spread = same[name].max() - same[name].min()
        if (spread > 1e-5).any():
            raise ValueError(f"Duplicate variants disagree on {name}")
    data = data.drop_duplicates(KEY).copy()
    if (data.groupby("variant").rotation.nunique() != data.rotation.nunique()).any():
        raise ValueError("Methods must be evaluated on the same rotations")
    return data, digest


def compare(rows, digest, reference=report.CONTROL):
    """Choose inside each fold, then give every complete scene equal weight."""
    valid = rows[rows.status == "ok"].copy()
    if reference not in set(valid.variant):
        raise ValueError("The chosen reference has no valid rows")
    pool = valid[~valid.variant.isin(["original", "stored"])].dropna(
        subset=["tune_mae"]
    )
    picks = pool.sort_values(
        ["rotation", "tile", "tune_mae", "variant"]
    ).drop_duplicates(["rotation", "tile"])
    accepted = pd.concat([valid, picks.assign(variant=POLICY)], ignore_index=True)
    # A missing rotation makes that tile ineligible for a method. Never
    # average a smaller subset of easier folds to rescue a candidate.
    k = rows.rotation.nunique()
    groups = accepted.groupby(["variant", "tile"])[list(report.SCORES)]
    scenes = groups.mean().where(groups.count() == k).dropna(subset=["mae"])
    base = scenes.loc[reference]
    summaries = []
    for variant in sorted({*rows.variant, POLICY}):
        group = scenes[scenes.index.get_level_values("variant") == variant].droplevel(0)
        row = dict(
            variant=variant,
            protocol="guarded",
            baseline_digest=digest,
            geometry_scope=(
                "varies by choice"
                if variant == POLICY
                else report.geometry_scope(variant, "guarded")
            ),
            visit_policy=report.VISIT_POLICY,
            detail_reference=report.DETAIL_REFERENCE,
            reference=reference,
            folds=k,
            attempted=rows.tile.nunique(),
            ok=len(group),
        )
        for name in report.SCORES:
            values = group[name].dropna()
            row[name] = values.median() if len(values) else np.nan
            if name in ("mae", "psf_mae", "sam_deg", "shift_lr", "edge_ncc"):
                sign = -1 if name == "edge_ncc" else 1
                row[name + "_n"] = len(values)
                info = report.paired(sign * values, sign * base[name])
                row.update({name + "_" + key: value for key, value in info.items()})
        summaries.append(row)
    summary = pd.DataFrame(summaries).sort_values(
        ["ok", "mae"], ascending=[False, True]
    )
    return summary, scenes.reset_index(), picks


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument(
        "--runs", nargs="+", required=True, help="Benchmark names for the same cohort"
    )
    p.add_argument("--name", required=True, help="Comparison output name")
    p.add_argument(
        "--reference", default=report.CONTROL, help="Variant for paired deltas"
    )
    args = p.parse_args(argv)
    root = args.root.expanduser().resolve()
    for name in [args.name, *args.runs]:
        run_root(root, name)
    out = root / "comparisons" / args.name
    if out.resolve() != out:
        p.error("Use a non-symlinked comparison directory")
    data, digest = merge([root / "benchmarks" / x for x in args.runs])
    summary, tiles, picks = compare(data, digest, args.reference)
    spec = dict(runs=args.runs, reference=args.reference, baseline_digest=digest)
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.json"
    if config.exists() and json.loads(config.read_text()) != spec:
        p.error("Comparison name is already in use for a different configuration")
    config.write_text(json.dumps(spec, indent=2))
    summary.to_csv(out / "summary.csv", index=False)
    tiles.to_parquet(out / "per_scene.parquet", compression="zstd", index=False)
    picks.to_parquet(out / "selections.parquet", compression="zstd", index=False)
    print(
        summary[
            [
                "variant",
                "ok",
                "mae",
                "sam_deg",
                "detail_cosine",
                "mae_median_delta",
                "mae_win_fraction",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
