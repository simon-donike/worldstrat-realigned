"""Build local image comparisons and standalone site assets (run from project root)."""
import argparse
from pathlib import Path

from worldstrat_realigned.cli import DEFAULT_ROOT, run_root

def main():
    sub = argparse.ArgumentParser(description=__doc__)
    sub.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sub.add_argument("--run")
    view = sub.add_mutually_exclusive_group()
    view.add_argument(
        "--projection-run",
        help="Overlay a completed projection experiment (default: backprojection when available)",
    )
    view.add_argument(
        "--baseline-only",
        action="store_true",
        help="Show the unprojected baseline only",
    )
    sub.add_argument("--output", type=Path)
    sub.add_argument(
        "--benchmarks",
        action="store_true",
        help="Include the saved WorldStrat Realigned benchmark charts",
    )
    sub.add_argument(
        "--scenes", nargs="+", help="Explicit scene IDs in display order"
    )
    args = sub.parse_args()
    if args.baseline_only and args.scenes is None:
        args.scenes = list(__import__("webassets").SHOWCASE)
    source_root = args.root.expanduser().resolve()
    root = run_root(source_root, args.run)
    from webassets import generate

    output = args.output or (root / "site" if args.run else Path("docs"))
    if not (args.run or args.baseline_only or args.projection_run):
        candidate = run_root(source_root, "backprojection")
        if (candidate / "projection.json").is_file() and (
            candidate / "release" / "checksums.sha256"
        ).is_file():
            args.projection_run = "backprojection"
    data = generate(
        root,
        output,
        args.scenes,
        source_root=source_root,
        benchmarks=args.benchmarks,
        projection_root=(
            run_root(source_root, args.projection_run)
            if args.projection_run
            else None
        ),
    )
    # Keep the standalone handbook and redirect aliases available offline.
    docs = Path("docs")
    if not (docs / "index.html").exists():
        docs = Path(__file__).resolve().parents[2] / "docs"
    if output.resolve() != docs.resolve():
        import shutil

        for name in (
            # Marketing shell and its static entry point.
            "index.html",
            "style.css",
            "site.js",
            "mark.svg",
            "worldstrat.bib",
            # Keep bookmarks to the former technical pages working.
            "guide.html",
            "manifest.html",
            "alignment.html",
            "metrics.html",
        ):
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(docs / name, target)
        handbook = docs / "handbook"
        handbook_target = output / "handbook"
        if handbook.is_dir() and not output.resolve().is_relative_to(
            handbook.resolve()
        ):
            shutil.copytree(handbook, handbook_target, dirs_exist_ok=True)
    print(f"Generated {len(data['scenes'])} comparisons in {output}")


if __name__ == "__main__":
    main()
