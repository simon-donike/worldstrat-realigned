"""Command line interface for local runs, release QA and the static exhibit."""

import argparse
import os
import re
from pathlib import Path

DEFAULT_ROOT = Path(
    os.environ.get("WORLDSTRAT_ROOT", "/work2/data/worldstrat-sisr")
).expanduser()


def run_root(root, run):
    """Keep the original cache and every named experiment disjoint."""
    if run is None:
        return root
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", run):
        raise ValueError("Use a short run name beginning with a letter or digit")
    target = root / "experiments" / run
    if target.resolve() != target:
        raise ValueError("An experiment directory cannot be a symbolic link")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(prog="worldstrat-sisr", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--root",
        default=DEFAULT_ROOT,
        type=Path,
        help="Directory containing cache, release and reports",
    )
    group = parser.add_subparsers(dest="command", required=True)
    for name in (
        "download",
        "download-native",
        "verify-sources",
        "build",
        "validate",
        "report",
        "project",
        "site",
    ):
        sub = group.add_parser(name, parents=[common])
        if name in ("build", "validate", "report", "site", "project"):
            sub.add_argument(
                "--run",
                required=name == "project",
                help="Isolate outputs under experiments/NAME and reuse the original source cache",
            )
        if name in (
            "download",
            "download-native",
            "verify-sources",
            "build",
            "project",
            "validate",
        ):
            sub.add_argument(
                "--limit",
                type=int,
                help="Use a reproducible diverse subset (pilot: 64)",
            )
            sub.add_argument(
                "--workers", type=int, default=8 if name.startswith("download") else 4
            )
        if name == "download":
            sub.add_argument(
                "--include-native",
                action="store_true",
                help="Also retain original SPOT PAN and multispectral TIFFs",
            )
        if name == "verify-sources":
            sub.add_argument(
                "--pairs-only",
                action="store_true",
                help="Verify just pansharpened SPOT and all L2A sources",
            )
        if name == "validate":
            sub.add_argument(
                "--replay",
                action="store_true",
                help="Verify original LR samples and replay the recorded HR corrections",
            )
        if name == "build":
            sub.add_argument(
                "--follow",
                action="store_true",
                help="Process tiles as they finish downloading",
            )
            sub.add_argument(
                "--force",
                action="store_true",
                help="Recompute even verified checkpoints",
            )
        if name == "project":
            sub.add_argument(
                "--method", choices=("luma", "smooth", "adjoint"), default="luma"
            )
        if name == "site":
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
                help="Include aggregate charts from the train and validation comparisons",
            )
            sub.add_argument(
                "--scenes", nargs="+", help="Explicit scene IDs in display order"
            )
    args = parser.parse_args(argv)
    if getattr(args, "workers", 1) < 1:
        parser.error("workers must be positive")
    if getattr(args, "limit", None) is not None and not 1 <= args.limit <= 3928:
        parser.error("limit must be between 1 and 3928")
    source_root = args.root.expanduser().resolve()
    try:
        root = run_root(source_root, getattr(args, "run", None))
    except ValueError as exc:
        parser.error(str(exc))
    if args.command == "download":
        from . import source, masks, pipeline

        masks.prepare_model(root / "cache" / pipeline.MODEL, download=True)
        source.download(
            root, args.limit, args.workers, include_native=args.include_native
        )
    elif args.command == "download-native":
        from .source import download

        download(root, args.limit, args.workers, native_only=True)
    elif args.command == "verify-sources":
        from .inventory import verify_sources

        print(
            verify_sources(
                root, limit=args.limit, workers=args.workers, native=not args.pairs_only
            )
        )
    elif args.command == "project":
        os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
        from .projection import build

        print(
            build(
                source_root,
                root,
                workers=args.workers,
                limit=args.limit,
                method=args.method,
            )
        )
    elif args.command == "build":
        if (root / "projection.json").exists():
            parser.error("Use a new run name for a baseline build")
        from .pipeline import build

        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        build(
            root,
            args.limit,
            args.workers,
            args.follow,
            args.force,
            source_root=source_root,
        )
    elif args.command == "validate":
        os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
        import cv2

        cv2.setNumThreads(1)
        from .validate import validate

        r = validate(
            root,
            expected_count=args.limit or 3928,
            workers=args.workers,
            replay_cache=source_root / "cache" if args.replay else None,
        )
        print({k: v for k, v in r.items() if k != "pair_checks"})
        if not r["valid"]:
            raise SystemExit(
                f"Validation failed. See {root/'reports'/'validation.json'}"
            )
    elif args.command == "report":
        from .report import generate

        print(generate(root))
    elif args.command == "site":
        from .webassets import generate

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
        if args.run:
            import shutil

            for name in (
                "index.html",
                "style.css",
                "site.js",
                "mark.svg",
                "worldstrat.bib",
            ):
                shutil.copyfile(Path("docs") / name, output / name)
        print(f"Generated {len(data['scenes'])} comparisons in {output}")


if __name__ == "__main__":
    main()
