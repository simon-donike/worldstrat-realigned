"""Check the frozen comparison on validation footprints unseen in the sweeps."""

import argparse

from worldstrat_realigned import bench_compare, benchmark, publish, source
from worldstrat_realigned.cli import DEFAULT_ROOT
from worldstrat_realigned.pipeline import checkpoint


def cohort(scenes, count=128):
    """Exclude training and exploratory validation areas using only split metadata."""
    ids = source.ids(scenes)
    val = [t for t in ids if scenes[t][0]["split"] == "val"]
    prior = [t for t in ids if scenes[t][0]["split"] == "train"] + val[:64]
    seen = [scenes[t][0]["bounds"] for t in prior]
    fresh = []
    for tile in val[64:]:
        bounds = scenes[tile][0]["bounds"]
        if any(publish._overlap(bounds, b) for b in seen):
            continue
        fresh.append(tile)
        seen.append(bounds)
        if len(fresh) == count:
            return fresh
    raise ValueError(f"Only {len(fresh)} non-overlapping tiles available")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tiles = cohort(source.catalogue(DEFAULT_ROOT / "cache"))
    missing = sum(not checkpoint(DEFAULT_ROOT, t).exists() for t in tiles)
    if missing:
        parser.error(f"{missing} required validation pairs are still missing")
    names = []
    for r in range(5):
        names.append(f"fresh-val-{r}")
        benchmark.main(
            [
                "--name",
                names[-1],
                "--split",
                "val",
                "--tiles",
                *tiles,
                "--rotation",
                str(r),
                "--workers",
                str(args.workers),
                "--geometry",
                "fixed",
                "--operator",
                "area",
                "psf",
                "--mapping",
                "affine",
                "coarse_multiscale",
                "--feedback",
                "none",
            ]
        )
    bench_compare.main(["--name", "fresh", "--runs", *names])


if __name__ == "__main__":
    main()
