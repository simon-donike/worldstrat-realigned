import pandas as pd

def _panel(table, variants, metric):
    """Use only the intersection of scenes with both metrics for every method."""
    w = (
        table[table.variant.isin(variants)]
        .pivot(index="tile", columns="variant", values=[metric, "mae"])
        .dropna()
    )
    if w.empty or set(w[metric].columns) != set(variants):
        raise ValueError("Missing complete benchmark comparisons")
    values = w.median()
    return {
        "n": len(w),
        "rows": [
            [name, round(values[metric, variant], 5), round(values["mae", variant], 6)]
            for variant, name in variants.items()
        ],
    }


def _benchmarks(root):
    train = pd.read_parquet(root / "comparisons/train/per_scene.parquet")
    val = pd.read_parquet(root / "comparisons/validation/per_scene.parquet")
    fresh = pd.read_parquet(root / "comparisons/fresh/per_scene.parquet")
    common = {
        "fixed/area/affine/none": "Robust affine",
        "fixed/area/histogram/none": "Histogram",
        "fixed/area/local_affine/none": "Local affine",
        "fixed/area/multiscale/none": "Multiscale",
        "fixed/psf/multiscale/none": "Multiscale + blur",
        "fixed/area/adaptive_affine/none": "Multiband affine",
        "fixed/area/quadratic/none": "Quadratic",
        "fixed/area/coarse_multiscale/none": "Coarse quadratic + local",
    }
    return {
        "fresh": _panel(
            fresh,
            {
                "fixed/area/affine/none": "Robust affine",
                "fixed/area/coarse_multiscale/none": "Coarse quadratic + local",
            },
            "sam_deg",
        ),
        "color": _panel(
            train, {**common, "fixed/opensr/affine/none": "OpenSR + affine"}, "sam_deg"
        ),
        "fusion": _panel(
            train,
            {
                "fixed/area/coarse_multiscale/none": "Published SPOT",
                "native_upsampled+fixed/area/coarse_multiscale/none": "Upsampled 6 m",
                "highpass_pan+fixed/area/coarse_multiscale/none": "High-pass PAN",
                "brovey_ratio+fixed/area/coarse_multiscale/none": "Local PAN ratio",
                "native_ratio+fixed/area/coarse_multiscale/none": "Native color ratio",
            },
            "detail_cosine",
        ),
        "geometry": _panel(
            train,
            {
                "bounds/area/affine/none": "Published bounds",
                "phase/area/affine/none": "Phase correlation",
                "ecc_translation/area/affine/none": "ECC translation",
                "ecc_affine/area/affine/none": "ECC affine",
                "dense_local/area/affine/none": "Optical flow",
                "sift_ransac/area/affine/none": "SIFT + RANSAC",
                "superglue/area/affine/none": "SuperGlue",
            },
            "shift_lr",
        ),
        "validation": _panel(
            val, {**common, "selected_on_tune": "Per-scene choice"}, "sam_deg"
        ),
    }
