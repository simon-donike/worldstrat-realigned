"""Measure three input-conditioned targets against their common baseline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import partial

import cv2
import numpy as np
import pandas as pd
import rasterio

from worldstrat_realigned import bench_score, projection
from worldstrat_realigned.cli import DEFAULT_ROOT


def compare(row, release):
    cv2.setNumThreads(1)
    with rasterio.open(release / row["hr"]) as ds:
        encoded = ds.read()
        valid = ds.dataset_mask() > 0
    with rasterio.open(release / row["lr"]) as ds:
        target = ds.read([4, 3, 2, 8])
    with rasterio.open(release / row["qa"]) as ds:
        qa = ds.read(1)
    # A display diagnostic independent of the area operator. Compare local
    # chromaticity against bilinear S2, excluding masked interpolation support.
    resize = lambda band: cv2.resize(
        band, valid.shape[::-1], interpolation=cv2.INTER_LINEAR
    )
    support = (resize((qa == 0).astype("float32")) > 0.99999) & valid
    sample = support[::3, ::3]
    rgb = np.stack([resize(b)[::3, ::3][sample] for b in target[:3]], axis=1).astype(
        float
    )
    ref = encoded.astype(np.float32) / 10000
    detail = bench_score.detail(ref, valid)

    def score(image, name):
        reduced = bench_score.area(image, qa.shape)[:, qa == 0].T.astype(float)
        metrics = projection.radiometry.comparison_metrics(
            reduced, target[:, qa == 0].T.astype(float)
        )
        full = image[:3, ::3, ::3][:, sample].T.astype(float)
        color = projection.radiometry.comparison_metrics(full, rgb)
        return dict(
            id=row["id"],
            method=name,
            mae=metrics["mae"],
            angle=metrics["sam_deg"],
            rgb_angle=color["sam_deg"],
            rgb_mae=color["mae"],
            **bench_score.compare_detail(detail, bench_score.detail(image, valid)),
        )

    rows = [score(ref, "baseline")]
    for method in projection.METHODS:
        out, _ = projection.project_encoded(encoded, valid, target, qa, method=method)
        rows.append(score(out.astype(np.float32) / 10000, method))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/projection.csv"))
    args = parser.parse_args()
    release = args.root / "release"
    df = pd.read_parquet(
        release / "metadata.parquet", columns=["id", "hr", "lr", "qa", "split"]
    )
    sample = (
        df[df.split == "train"].sort_values("id").sample(args.limit, random_state=42)
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores = pd.DataFrame(
            [
                r
                for group in pool.map(
                    partial(compare, release=release), sample.to_dict("records")
                )
                for r in group
            ]
        )
    summary = scores.groupby("method").median(numeric_only=True)
    summary["scenes"] = scores.groupby("method").size()
    print(summary.to_string())
    print(scores.groupby("method").count())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out)
