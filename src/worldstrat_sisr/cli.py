"""Command line interface for local runs, release QA and the static exhibit."""

import argparse
import os
from pathlib import Path

DEFAULT_ROOT = Path("/work2/data/worldstrat-sisr")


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
    for name in ("download", "build", "validate", "report", "site"):
        sub = group.add_parser(name, parents=[common])
        if name in ("download", "build", "validate"):
            sub.add_argument(
                "--limit",
                type=int,
                help="Use a reproducible diverse subset (pilot: 64)",
            )
            sub.add_argument(
                "--workers", type=int, default=8 if name == "download" else 4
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
        if name == "site":
            sub.add_argument("--output", type=Path, default=Path("docs"))
            sub.add_argument(
                "--scenes", nargs="+", help="Explicit scene IDs in display order"
            )
    args = parser.parse_args(argv)
    if getattr(args, "workers", 1) < 1:
        parser.error("workers must be positive")
    if getattr(args, "limit", None) is not None and not 1 <= args.limit <= 3928:
        parser.error("limit must be between 1 and 3928")
    root = args.root.expanduser().resolve()
    if args.command == "download":
        from . import source, masks, pipeline

        masks.prepare_model(root / "cache" / pipeline.MODEL, download=True)
        source.download(root, args.limit, args.workers)
    elif args.command == "build":
        from .pipeline import build

        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        build(root, args.limit, args.workers, args.follow, args.force)
    elif args.command == "validate":
        from .validate import validate

        r = validate(root, expected_count=args.limit or 3928, workers=args.workers)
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

        data = generate(root, args.output, args.scenes)
        print(f"Generated {len(data['scenes'])} comparisons in {args.output}")


if __name__ == "__main__":
    main()
