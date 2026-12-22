"""One fixed match score for candidate visits and final pairs.

The band guarantees minimum quality across the individual measurements.
Weights order pairs within the band. The score is independent of the split,
the other candidates and the distribution of scores in a release.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

CATEGORY_MINIMUMS = {"review": 0.0, "balanced": 0.60, "tight": 0.80}
DEFAULT_MIN_QUALITY = CATEGORY_MINIMUMS["balanced"]
# Median residual in native SPOT pixels, spectral angle in degrees, proxy MAE.
TIGHT_LIMITS = (1.5, 3.0, 0.020)
BALANCED_LIMITS = (2.0, 4.0, 0.030)
MIN_CLEAR = 0.90
MAX_GAP_DAYS = 14
MAX_P90_LR = 0.50


def quality_category(score: float) -> str:
    """Return one disjoint label, using inclusive lower bounds."""
    if not 0 <= score <= 1:
        raise ValueError("quality score must be in [0, 1]")
    if score >= CATEGORY_MINIMUMS["tight"]:
        return "tight"
    if score >= CATEGORY_MINIMUMS["balanced"]:
        return "balanced"
    return "review"


def _agreement(ratio: float) -> float:
    return 1.0 / (1.0 + ratio * ratio)


def quality_score(row: Mapping[str, Any]) -> float:
    """Score the held-out proxy fit and registration, never projected pixels."""
    if (
        row.get("model_error")
        or row.get("date_mismatch")
        or row.get("registration_reliable") != True
        or row.get("spectral_reliable") != True
    ):
        return 0.0
    values = [
        row.get(k)
        for k in (
            "clear_fraction",
            "delta_days",
            "residual_median_hr",
            "residual_p90_lr",
            "sam_deg",
            "mae",
            "ncc_after",
        )
    ]
    if any(v is None or not math.isfinite(v) for v in values):
        return 0.0
    clear, days, median, local, angle, mae, ncc = map(float, values)
    if min(median, local, angle, mae) < 0 or clear <= 0:
        return 0.0
    clear = min(clear, 1.0)
    days = abs(days)
    ncc = min(1.0, max(0.0, ncc))
    lower, upper = 0.0, CATEGORY_MINIMUMS["balanced"]
    if clear >= MIN_CLEAR and days <= MAX_GAP_DAYS and local <= MAX_P90_LR:
        errors = (median, angle, mae)
        if all(x <= limit for x, limit in zip(errors, TIGHT_LIMITS)):
            lower, upper = CATEGORY_MINIMUMS["tight"], 1.0
        elif all(x <= limit for x, limit in zip(errors, BALANCED_LIMITS)):
            lower, upper = CATEGORY_MINIMUMS["balanced"], CATEGORY_MINIMUMS["tight"]

    # A good global fit cannot hide a local displacement. Likewise, a near-zero
    # spectral angle can coexist with a large absolute brightness error.
    geometry = _agreement(max(median / TIGHT_LIMITS[0], local / MAX_P90_LR))
    spectral = _agreement(max(angle / TIGHT_LIMITS[1], mae / TIGHT_LIMITS[2]))
    timing = _agreement(days / MAX_GAP_DAYS)
    agreement = geometry**0.40 * spectral**0.40 * timing**0.10 * ncc**0.10
    return lower + (upper - lower) * clear * agreement


def rank(row: Mapping[str, Any]) -> tuple:
    """Nearest tight, then nearest balanced, else highest scoring available."""
    score = row["quality_score"]
    days = row.get("delta_days")
    gap = abs(days) if days is not None and math.isfinite(days) else math.inf
    if score >= CATEGORY_MINIMUMS["balanced"]:
        return (0 if score >= CATEGORY_MINIMUMS["tight"] else 1, gap, row["n"])
    clear = row.get("clear_fraction")
    clear = clear if clear is not None and math.isfinite(clear) else 0
    return (2, -score, -clear, gap, row["n"])


def legacy_quality_score(row: Mapping[str, Any]) -> float:
    """Reproduce the v1.0.2 arithmetic score for integrity checks only."""
    if row.get("model_error"):
        return 0.0

    def finite(key, default=math.inf):
        value = row.get(key)
        return float(value) if value is not None and math.isfinite(value) else default

    def unit(key):
        return min(1.0, max(0.0, finite(key, 0.0)))

    timing = 0 if row.get("date_mismatch") else 1 / (1 + abs(finite("delta_days")) / 40)
    geometry = color = 0
    if row.get("registration_reliable"):
        geometry = 1 / (
            1
            + max(
                abs(finite("residual_median_hr")), abs(finite("residual_p90_lr")) / 0.5
            )
        )
    if row.get("spectral_reliable"):
        color = 1 / (1 + abs(finite("sam_deg")) / 2)
    return unit("clear_fraction") * (timing + geometry + color + unit("ncc_after")) / 4
