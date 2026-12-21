"""Generate a portable, offline quality report for a materialised release."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

RGBN_LR_BANDS = (4, 3, 2, 8)


def _number(value: Any, default: float = np.nan) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def _metric(row: pd.Series, *names: str) -> float | None:
    for name in names:
        if name in row:
            value = _number(row.get(name))
            if np.isfinite(value):
                return float(value)
    return None


def _rel_path(release: Path, value: Any) -> Path | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    path = Path(str(value))
    return path if path.is_absolute() else release / path


def _read(path: Path | None) -> np.ndarray | None:
    if path is None or not path.exists():
        return None
    with rasterio.open(path) as src:
        return src.read()


def _scale(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    good = np.isfinite(x)
    if not good.any():
        return np.zeros_like(x)
    lo, hi = np.nanpercentile(x[good], (1, 99))
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((x - lo) / (hi - lo), 0, 1)


def _rgb(
    arr: np.ndarray | None, bands: tuple[int, int, int] = (0, 1, 2)
) -> np.ndarray | None:
    if arr is None or arr.ndim != 3 or arr.shape[0] <= max(bands):
        return None
    return np.moveaxis(_scale(arr[list(bands)]), 0, -1)


def _band(arr: np.ndarray | None, index: int) -> np.ndarray | None:
    if arr is None or arr.ndim != 3 or index >= arr.shape[0]:
        return None
    return _scale(arr[index])


def _resize_chw(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = map(int, shape)
    return np.stack(
        [
            cv2.resize(
                np.nan_to_num(x).astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_AREA,
            )
            for x in arr
        ]
    )


def _qa_valid(qa: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if qa is None or qa.size == 0:
        return np.ones(shape, dtype=bool)
    q = qa[0] if qa.ndim == 3 else qa
    if q.shape != shape:
        q = cv2.resize(
            q.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
        )
    return q == 0


def _savefig(path: Path, fig: plt.Figure) -> str:
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path.name


def _select_examples(frame: pd.DataFrame, n: int, worst: bool = False) -> pd.DataFrame:
    if frame.empty or n <= 0:
        return frame
    score = pd.to_numeric(
        frame.get("sam_deg", pd.Series(np.nan, index=frame.index)), errors="coerce"
    ).fillna(-1 if worst else 999)
    return (
        frame.assign(_score=score)
        .sort_values("_score", ascending=worst)
        .head(n)
        .drop(columns=["_score"])
    )


def _plot_coverage(df: pd.DataFrame, out: Path) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    if {"lon", "lat"}.issubset(df.columns) and not df.empty:
        c = pd.to_numeric(df.get("sam_deg", 0), errors="coerce").fillna(0)
        sc = ax.scatter(
            pd.to_numeric(df.lon, errors="coerce"),
            pd.to_numeric(df.lat, errors="coerce"),
            c=c,
            s=5,
            cmap="viridis",
        )
        fig.colorbar(sc, ax=ax, label="spectral angle (degrees)")
    ax.set(
        xlabel="longitude",
        ylabel="latitude",
        title="WorldStrat-SISR geographic coverage",
    )
    return _savefig(out / "coverage.png", fig)


def _plot_quality(df: pd.DataFrame, out: Path) -> str:
    fields = [
        ("residual_median_lr", "median residual · LR px"),
        ("sam_deg", "spectral angle · degrees"),
        ("clear_fraction", "clear fraction"),
    ]
    fig, axes = plt.subplots(1, len(fields), figsize=(12, 3.2))
    for ax, (field, label) in zip(np.atleast_1d(axes), fields):
        values = pd.to_numeric(
            df.get(field, pd.Series(dtype=float)), errors="coerce"
        ).dropna()
        if not values.empty:
            ax.hist(
                values,
                bins=min(40, max(5, int(np.sqrt(len(values))))),
                color="#3b82f6",
                alpha=0.85,
            )
        ax.set(title=label, ylabel="pairs")
    return _savefig(out / "quality_metrics.png", fig)


def _plot_before_after(df: pd.DataFrame, out: Path) -> str:
    pairs = [
        ("sam_before_deg", "sam_deg", "spectral angle (degrees)"),
        ("ncc_before", "ncc_after", "NCC"),
        ("residual_initial_lr", "residual_median_lr", "residual (LR px)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, (before, after, label) in zip(axes, pairs):
        x = pd.to_numeric(
            df.get(before, pd.Series(dtype=float)), errors="coerce"
        ).dropna()
        y = pd.to_numeric(
            df.get(after, pd.Series(dtype=float)), errors="coerce"
        ).dropna()
        has_hist = False
        if not x.empty:
            ax.hist(x, bins=20, alpha=0.5, label="before", color="#7b8794")
            has_hist = True
        if not y.empty:
            ax.hist(y, bins=20, alpha=0.7, label="after", color="#ef6c43")
            has_hist = True
        ax.set_title(label)
        if has_hist:
            ax.legend(frameon=False, fontsize=8)
    return _savefig(out / "before_after_metrics.png", fig)


def _downsample_residual(
    lr: np.ndarray | None, hr: np.ndarray | None, qa: np.ndarray | None
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if (
        lr is None
        or hr is None
        or lr.ndim != 3
        or hr.ndim != 3
        or lr.shape[0] < 4
        or hr.shape[0] < 3
    ):
        return None, None
    shape = lr.shape[1:]
    hr_rgb = _resize_chw(hr[:3], shape)
    if np.nanpercentile(hr_rgb, 99) > 2:
        hr_rgb /= 10000.0
    residual = np.mean(np.abs(hr_rgb - lr[[3, 2, 1]].astype(np.float32)), axis=0)
    valid = _qa_valid(qa, shape)
    return np.where(valid, residual, np.nan), valid


def _plot_pair(release: Path, row: pd.Series, out: Path, suffix: str) -> str | None:
    lr = _read(_rel_path(release, row.get("lr")))
    hr = _read(_rel_path(release, row.get("hr")))
    qa = _read(_rel_path(release, row.get("qa")))
    lr_rgb, hr_rgb = _rgb(lr, (3, 2, 1)), _rgb(hr, (0, 1, 2))
    if lr_rgb is None and hr_rgb is None:
        return None
    residual, _ = _downsample_residual(lr, hr, qa)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), constrained_layout=True)
    axes = axes.ravel()
    if lr_rgb is not None:
        axes[0].imshow(lr_rgb)
    axes[0].set_title(f"LR observed · RGB\n{row.get('id', '')}")
    if (nir := _band(lr, 7)) is not None:
        axes[1].imshow(nir, cmap="magma", vmin=0, vmax=1)
    axes[1].set_title("LR observed · NIR")
    if hr_rgb is not None:
        axes[2].imshow(hr_rgb)
    axes[2].set_title("HR harmonized · RGB")
    if (nir := _band(hr, 3)) is not None:
        axes[3].imshow(nir, cmap="magma", vmin=0, vmax=1)
    axes[3].set_title("HR harmonized · NIR")
    if residual is not None:
        vmax = (
            max(0.05, float(np.nanpercentile(residual, 98)))
            if np.isfinite(residual).any()
            else 0.05
        )
        im = axes[4].imshow(residual, cmap="inferno", vmin=0, vmax=vmax)
        fig.colorbar(
            im, ax=axes[4], fraction=0.046, pad=0.03, label="mean absolute reflectance"
        )
    axes[4].set_title("Absolute RGB residual\nHR reduced to LR grid")
    if residual is not None and lr is not None and hr is not None:
        small = _resize_chw(hr[:3], lr.shape[1:])
        if np.nanpercentile(small, 99) > 2:
            small /= 10000.0
        ghr = cv2.cvtColor(np.moveaxis(np.clip(small, 0, 1), 0, -1), cv2.COLOR_RGB2GRAY)
        glr = cv2.cvtColor(
            np.moveaxis(np.clip(lr[[3, 2, 1]], 0, 1), 0, -1), cv2.COLOR_RGB2GRAY
        )
        edge_hr, edge_lr = cv2.Canny((ghr * 255).astype(np.uint8), 40, 100), cv2.Canny(
            (glr * 255).astype(np.uint8), 40, 100
        )
        overlay = np.zeros((*edge_hr.shape, 3), dtype=np.float32)
        overlay[..., 0], overlay[..., 1] = edge_lr > 0, edge_hr > 0
        axes[5].imshow(overlay)
    axes[5].set_title("Registration edge overlay\nred LR · green HR")
    if qa is not None:
        axes[6].imshow(qa[0], cmap="tab20", vmin=0, vmax=15)
    axes[6].set_title("QA flags")

    def fmt(*names: str) -> str:
        value = _metric(row, *names)
        return "—" if value is None else f"{value:.3f}"

    axes[7].text(
        0.04,
        0.85,
        f"SAM {fmt('sam_before_deg')} → {fmt('sam_deg')}°\nNCC {fmt('ncc_before')} → {fmt('ncc_after')}\nResidual {fmt('residual_initial_lr')} → {fmt('residual_median_lr')} LR px",
        va="top",
        fontsize=12,
    )
    for ax in axes:
        ax.axis("off")
    return _savefig(out / f"pair_{suffix}.png", fig)


def _html(df: pd.DataFrame, images: list[str], generated: str) -> str:
    counts = df.get("split", pd.Series(dtype=str)).value_counts().to_dict()
    passed = (
        int(
            df.get("quality_pass", pd.Series(dtype=bool))
            .fillna(False)
            .astype(bool)
            .sum()
        )
        if not df.empty
        else 0
    )

    def summary(field: str) -> str:
        values = pd.to_numeric(
            df.get(field, pd.Series(dtype=float)), errors="coerce"
        ).dropna()
        return f"{float(values.median()):.3f}" if not values.empty else "—"

    metrics = (
        ("sam_before_deg", "SAM before"),
        ("sam_deg", "SAM after"),
        ("ncc_before", "NCC before"),
        ("ncc_after", "NCC after"),
        ("residual_initial_lr", "residual before · LR px"),
        ("residual_median_lr", "residual after · LR px"),
        ("area_mae_before", "Area-averaged MAE · original SPOT"),
        ("area_mae_after", "Area-averaged MAE · stored target"),
        ("area_sam_deg_before", "Area-averaged SAM · original SPOT (°)"),
        ("area_sam_deg_after", "Area-averaged SAM · stored target (°)"),
    )
    table = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{summary(field)}</td></tr>"
        for field, label in metrics
    )
    figs = "".join(
        f'<figure><img src="{html.escape(name)}" loading="lazy"><figcaption>{html.escape(name)}</figcaption></figure>'
        for name in images
    )
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>WorldStrat-SISR quality report</title><style>body{{font:15px system-ui,sans-serif;max-width:1100px;margin:2rem auto;color:#202124}}img{{max-width:100%}}figure{{display:inline-block;vertical-align:top;width:48%;margin:.5rem}}table{{border-collapse:collapse}}td,th{{padding:.3rem .6rem;border-bottom:1px solid #ddd}}</style></head><body><h1>WorldStrat-SISR quality report</h1><p>Generated {html.escape(generated)}. This report is fully offline.</p><table><tr><th>pairs</th><th>quality pass</th><th>splits</th></tr><tr><td>{len(df)}</td><td>{passed}</td><td>{html.escape(json.dumps(counts, sort_keys=True))}</td></tr></table><h2>Before → after summary</h2><table>{table}</table>{figs}</body></html>"""


def generate(root: str | Path, *, max_examples: int = 4) -> Path:
    root = Path(root)
    release, manifest = root / "release", root / "release" / "metadata.parquet"
    if not manifest.exists():
        raise FileNotFoundError(f"manifest not found: {manifest}")
    df = pd.read_parquet(manifest)
    out = root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    images = [
        _plot_coverage(df, out),
        _plot_quality(df, out),
        _plot_before_after(df, out),
    ]
    best = _select_examples(df, max_examples, False)
    worst = _select_examples(df, max_examples, True)
    examples = (
        pd.concat([best, worst]).drop_duplicates(subset=["id"]) if not df.empty else df
    )
    for i, (_, row) in enumerate(examples.iterrows()):
        image = _plot_pair(release, row, out, str(i))
        if image:
            images.append(image)
    index = out / "index.html"
    index.write_text(
        _html(df, images, pd.Timestamp.utcnow().isoformat()), encoding="utf-8"
    )
    return index


__all__ = ["generate"]
