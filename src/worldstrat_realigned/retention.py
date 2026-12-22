"""Retention curves for the pair quality score.

The release keeps every materialised pair.  This module describes what a
consumer would retain after applying a score cutoff, without changing either
the manifest or the underlying assets.
"""

from __future__ import annotations

import csv
import html
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

from .quality import CATEGORY_MINIMUMS, DEFAULT_MIN_QUALITY

_SPLITS = ("all", "train", "val", "test", "unknown")


def _score(row: Mapping[str, Any]) -> float:
    try:
        value = float(row.get("quality_score", 0.0))
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def _split(row: Mapping[str, Any]) -> str:
    value = str(row.get("split", "unknown") or "unknown").lower()
    return value if value in _SPLITS[1:] else "unknown"


def _rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"score": min(1.0, max(0.0, _score(row))), "split": _split(row)} for row in rows
    ]


def _counts(
    records: list[dict[str, Any]], threshold: float, split: str
) -> tuple[int, int, float, float]:
    selected = (
        records if split == "all" else [r for r in records if r["split"] == split]
    )
    total = len(selected)
    kept = sum(r["score"] >= threshold for r in selected)
    dropped = total - kept
    return (
        total,
        kept,
        kept / total if total else 0.0,
        dropped / total if total else 0.0,
    )


def retention_payload(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Use the same inclusive cutoffs for the explorer, handbook and CSV."""
    records = _rows(rows)
    return {
        "defaultMin": DEFAULT_MIN_QUALITY,
        "categories": CATEGORY_MINIMUMS,
        "splits": {
            split: [_counts(records, i / 100, split)[1] for i in range(101)]
            for split in _SPLITS
        },
    }


def write_retention(
    rows: Iterable[Mapping[str, Any]], out: str | Path
) -> tuple[Path, Path]:
    """Write the score retention table and an SVG summary.

    The CSV has one row for each of 101 exact cutoffs and each split.  A pair
    with a score equal to the cutoff is retained.  Invalid or missing scores
    are represented as zero, matching the public score contract.
    """

    records = _rows(rows)
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "quality-retention.csv"
    fields = (
        "threshold",
        "split",
        "total",
        "kept",
        "dropped",
        "kept_fraction",
        "dropped_fraction",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in range(101):
            threshold = i / 100
            for split in _SPLITS:
                total, kept, kept_fraction, dropped_fraction = _counts(
                    records, threshold, split
                )
                writer.writerow(
                    {
                        "threshold": f"{threshold:.2f}",
                        "split": split,
                        "total": total,
                        "kept": kept,
                        "dropped": total - kept,
                        "kept_fraction": f"{kept_fraction:.8f}",
                        "dropped_fraction": f"{dropped_fraction:.8f}",
                    }
                )
    svg_path = output / "quality-retention.svg"
    _write_svg(records, svg_path)
    return csv_path, svg_path


def _write_svg(records: list[dict[str, Any]], path: Path) -> None:
    """Write a compact, standalone, high-contrast retention curve."""

    width, height = 650, 460
    left, right, top, bottom = 62, 24, 94, 355
    plot_width, plot_height = width - left - right, bottom - top
    category_items = list(CATEGORY_MINIMUMS.items())
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc" font-family="Helvetica Neue,Arial,sans-serif">',
        '<title id="title">Pairs retained above each quality-score cutoff</title>',
        '<desc id="desc">Two curves show the share of all pairs retained and dropped as the quality-score cutoff increases from zero to one. Dashed guides mark the review, balanced, and tight categories.</desc>',
        '<rect width="100%" height="100%" fill="#f7f6f0"/>',
        '<text x="30" y="34" font-size="22" font-weight="600" fill="#19221b">Quality-score retention</text>',
        '<text x="30" y="58" font-size="14" fill="#585e55">Retained pairs with quality_score ≥ cutoff · score 0–1</text>',
    ]
    for frac in (0, 0.25, 0.5, 0.75, 1):
        y = bottom - frac * plot_height
        lines.append(f'<path d="M{left} {y:.1f}H{width-right}" stroke="#d7d9d2"/>')
        lines.append(
            f'<text x="{left-10}" y="{y+5:.1f}" text-anchor="end" font-size="12" fill="#585e55">{frac:.0%}</text>'
        )
    for frac in (0, 0.25, 0.5, 0.75, 1):
        x = left + frac * plot_width
        lines.append(f'<path d="M{x:.1f} {bottom}V{bottom+6}" stroke="#585e55"/>')
        lines.append(
            f'<text x="{x:.1f}" y="{bottom+25}" text-anchor="middle" font-size="12" fill="#585e55">{frac:.2f}</text>'
        )
    lines.append(
        f'<text x="{left+plot_width/2:.1f}" y="{bottom+48}" text-anchor="middle" font-size="13" fill="#585e55">minimum quality score</text>'
    )
    kept_points, dropped_points = [], []
    for i in range(101):
        threshold = i / 100
        total, kept, kept_fraction, dropped_fraction = _counts(
            records, threshold, "all"
        )
        x = left + threshold * plot_width
        kept_points.append(f"{x:.1f},{bottom - kept_fraction * plot_height:.1f}")
        dropped_points.append(f"{x:.1f},{bottom - dropped_fraction * plot_height:.1f}")
    lines.append(
        f'<polyline points="{" ".join(kept_points)}" fill="none" stroke="#19221b" stroke-width="3"/>'
    )
    lines.append(
        f'<polyline points="{" ".join(dropped_points)}" fill="none" stroke="#c74317" stroke-width="2.5" stroke-dasharray="7 4"/>'
    )
    for i, (name, threshold) in enumerate(category_items):
        if not 0 <= threshold <= 1:
            continue
        x = left + threshold * plot_width
        colour = ("#4263a6", "#28734e", "#c74317")[i % 3]
        lines.append(
            f'<path d="M{x:.1f} {top}V{bottom}" stroke="{colour}" stroke-dasharray="4 4" opacity=".8"/>'
        )
        suffix = " · default" if threshold == DEFAULT_MIN_QUALITY else ""
        lines.append(
            f'<text x="{x:.1f}" text-anchor="{"middle" if threshold else "start"}" y="{top-8}" font-size="12" fill="{colour}">{html.escape(str(name))} {float(threshold):.2f}{suffix}</text>'
        )
    legend_y = 416
    legend = [("kept", "#19221b", 3, ""), ("dropped", "#c74317", 2.5, "7 4")]
    x = left
    for label, colour, weight, dash in legend:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{x}" x2="{x+20}" y1="{legend_y}" y2="{legend_y}" stroke="{colour}" stroke-width="{weight}"{dash_attr}/>'
        )
        lines.append(
            f'<text x="{x+27}" y="{legend_y+4}" font-size="12" fill="#585e55">{html.escape(label)}</text>'
        )
        x += 105
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


__all__ = ["retention_payload", "write_retention"]
