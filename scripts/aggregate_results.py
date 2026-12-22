"""Export only method-level statistics. Never copy individual observations."""

from pathlib import Path

import pandas as pd

from worldstrat_realigned.cli import DEFAULT_ROOT

# Keep a strict projection so tile IDs, coordinates and dates stay local.
COLUMNS = [
    "variant",
    "protocol",
    "geometry_scope",
    "baseline_digest",
    "folds",
    "attempted",
    "ok",
    "mae",
    "mae_paired",
    "mae_median_delta",
    "mae_lower",
    "mae_upper",
    "mae_win_fraction",
    "mae_red",
    "mae_green",
    "mae_blue",
    "mae_nir",
    "rmse",
    "p95_abs",
    "psf_mae",
    "sam_deg",
    "sam_deg_n",
    "sam_deg_median_delta",
    "sam_deg_lower",
    "sam_deg_upper",
    "sam_deg_win_fraction",
    "shift_lr",
    "shift_lr_n",
    "edge_ncc",
    "detail_cosine",
    "detail_ratio",
    "clipped",
]


def export(root, out):
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "factorial", "validation", "fresh"):
        table = pd.read_csv(root / "comparisons" / name / "summary.csv")
        if set(table.protocol) != {"guarded"}:
            raise ValueError(f"{name} must only contain guarded measurements")
        table[COLUMNS].to_csv(out / f"{name}.csv", index=False, float_format="%.8g")
    for run in ("consistency-train", "cubic-consistency-train"):
        table = pd.read_csv(root / "benchmarks" / run / "summary.csv")
        if set(table.protocol) != {"consistency"}:
            raise ValueError("Expected the separate consistency protocol")
        table["folds"] = 1
        table[COLUMNS].to_csv(out / f"{run}.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    export(DEFAULT_ROOT, Path("results"))
