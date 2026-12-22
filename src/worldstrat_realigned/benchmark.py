"""Cross alignment methods without writing to a source tile or baseline pair."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio

from . import (
    bench_backprojection as feedback,
    bench_fusion,
    bench_geometry as geo,
    bench_radiometry as radio,
)
from . import bench_score as score, pipeline, registration, source
from .cli import DEFAULT_ROOT, run_root

CONTROL = "fixed/area/affine/none"


def combinations(geometry, operator, mapping, correction, fusion=("published",)):
    """Include the same matched affine control in every run."""
    methods = [
        (g if f == "published" else f + "+" + g, d, m, b)
        for f, g, d, m, b in itertools.product(
            fusion, geometry, operator, mapping, correction
        )
        if m != "identity" or d == operator[0] or b != "none"
    ]
    return list(dict.fromkeys([tuple(CONTROL.split("/")), *methods]))


def original_pair(root, run, tile):
    pair = json.loads(pipeline.checkpoint(run, tile).read_text())["pair"]
    if "source_splits" in pair:
        pair.update(source.split_fields(pair["source_splits"]))
    release = run / "release"
    # Verify both the exact original payload and all 12 decoded samples, including invalid edges.
    with zipfile.ZipFile(source.cache_path(root / "cache", tile, source.LR)) as archive:
        data = archive.read(pair["source_lr"])
    if hashlib.sha256(data).hexdigest() != pair["source_lr_sha256"]:
        raise ValueError(f"{tile}: original LR digest mismatch")
    lr = pipeline.read_tiff(data)[0]
    with rasterio.open(release / pair["lr"]) as ds:
        if not np.array_equal(lr, ds.read(), equal_nan=True):
            raise ValueError(f"{tile}: LR is not the selected observation")
    target = lr[[3, 2, 1, 7]].astype("float32")
    target.setflags(write=False)
    with rasterio.open(release / pair["qa"]) as ds:
        clear = (ds.read(1) & 7) == 0
    hr_path = source.cache_path(root / "cache", tile, source.HR)
    if source.digest(hr_path) != pair["source_hr_sha256"]:
        raise ValueError(f"{tile}: original SPOT digest mismatch")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
        with rasterio.open(hr_path) as ds:
            hr = ds.read().astype("float32")
    return pair, hr, target, clear


def _match(name, pair, proxy, visible, fit):
    if name == "bounds":
        return np.eye(2, 3), None, {}
    if name == "fixed":
        return (
            np.asarray(pair["warp_matrix"]).reshape(2, 3),
            pair.get("inverse_field_lr"),
            {},
        )
    if name == "refit":
        matrix, meta = registration.register(proxy, visible, fit)
        if meta["registration_method"] == "bounds":
            return None, None, {"reason": "No reliable refit beyond geographic bounds"}
        return matrix, meta.get("inverse_field_lr"), meta
    if name == "superglue":
        from .bench_superglue import match

        matrix, meta = match(proxy, visible, fit)
        return matrix, None, meta
    return geo.match(proxy, visible, fit, name)


def operator(name, shape, aligned=None, visible=None, fit=None):
    if name == "adaptive":
        # Select a separate extra Gaussian response per band from fit blocks.
        src = score.area(aligned, shape)
        mask = cv2.erode(fit.astype("uint8"), np.ones((7, 7), np.uint8)) > 0
        sigmas = []

        def blur(x, s):
            return cv2.GaussianBlur(x, (0, 0), s) if s else x

        for x, y in zip(src, visible):
            best = -2
            sigma = 0.0
            for s in (0.0, 0.35, 0.5, 0.65, 0.85, 1.1, 1.4):
                value = registration._ncc(blur(x, s), y, mask)
                if value is not None and value > best + 0.0001:
                    best, sigma = value, s
            sigmas.append(sigma)
        return lambda x: np.stack(
            [blur(b, s) for b, s in zip(score.area(x, shape), sigmas)]
        )
    if name == "psf":
        return lambda x: score.fixed_psf(score.area(x, shape))
    if name == "area":
        return lambda x: score.area(x, shape)
    from .bench_degradation import degrade

    return lambda x: degrade(x, shape, name)


def _error(row, exc):
    row.update(status="failed", reason=str(exc)[:400])


def evaluate(root, run, tile, methods, consistency=False, rotation=0, save_to=None):
    pair, hr, target, clear = original_pair(root, run, tile)
    valid = np.isfinite(hr).all(axis=0) & np.any(hr != 0, axis=0)
    shape = target.shape[1:]
    proxy, support = registration.prepare_hr(hr, valid, shape)
    folds = score.blocks(tile, clear & support, rotation)
    fit, tune, test = folds
    if consistency:
        # A separate, deliberately in-sample diagnostic. Keep scoring coordinates
        # unchanged to isolate the effect of using the observed values there.
        fit = (
            cv2.erode((clear & support).astype("uint8"), np.ones((3, 3), np.uint8)) > 0
        )
        folds = (fit, tune, test)
    common = dict(
        tile=tile,
        split=pair["split"],
        source=pair["source"],
        visit=pair["n"],
        rotation=rotation,
        protocol="consistency" if consistency else "guarded",
        lr_sha256=pair["source_lr_sha256"],
        lr=pair.get("lr"),
        source_hr_sha256=pair.get("source_hr_sha256"),
        baseline_pass=pair["quality_pass"],
        fit_pixels=int(fit.sum()),
        tune_pixels=int(tune.sum()),
        test_pixels=int(test.sum()),
    )
    rows = {
        s: {**common, "variant": s, "status": "pending"}
        for s in ["original", "stored", *("/".join(m) for m in methods)]
    }
    if fit.sum() < 128 or min(test.sum(), tune.sum()) < 64:
        for row in rows.values():
            _error(row, "Insufficient clear spatial blocks")
        return list(rows.values())
    visible = score.blind(target, fit)
    visible.setflags(write=False)
    raw = hr / 10000
    rows["original"].update(
        status="ok",
        **score.metrics(raw, score.detail(raw, valid), valid, target, folds),
    )
    for geom in dict.fromkeys(m[0] for m in methods):
        subset = [m for m in methods if m[0] == geom]
        start = time.perf_counter()
        try:
            fusion, _, matcher = geom.rpartition("+")
            source_image, source_mask, guide = hr, valid, proxy
            if fusion:
                source_image = bench_fusion.fuse(root, tile, fusion, hr.shape[1:])
                source_mask = np.isfinite(source_image).all(0) & np.any(
                    source_image != 0, axis=0
                )
                guide, _ = registration.prepare_hr(source_image, source_mask, shape)
            mat, field, diag = _match(matcher, pair, guide, visible, fit)
            for m in subset:
                rows["/".join(m)].update(
                    matches=diag.get("matches"), inliers=diag.get("inliers")
                )
            if mat is None:
                raise ValueError(diag.get("reason") or "No spatial transform")
            if not np.isfinite(mat).all() or np.linalg.det(mat[:, :2]) <= 0:
                raise ValueError("Invalid spatial transform")
            aligned, mask = registration.warp(
                source_image, source_mask, mat, shape, field
            )
            aligned = aligned / 10000
            reference = aligned
            if fusion:
                reference, published_mask = registration.warp(
                    hr, valid, mat, shape, field
                )
                reference = reference / 10000
                mask = mask & published_mask
            # A method may not improve its score by losing difficult evaluation pixels.
            coverage = score.area(mask[None].astype("float32"), shape)[0]
            if (coverage[tune | test] < 0.999).any():
                raise ValueError("Transform does not cover the fixed scoring pixels")
            train = fit & (coverage > 0.999)
            # Compare every method (including stored and experimental fusion)
            # to the published uncalibrated SPOT under the same geometry.
            raw_detail = score.detail(reference, mask)
            elapsed = time.perf_counter() - start
        except Exception as exc:
            for m in subset:
                _error(rows["/".join(m)], exc)
            if geom == "fixed":
                _error(rows["stored"], exc)
            continue
        if geom == "fixed":
            with rasterio.open(run / "release" / pair["hr"]) as ds:
                stored = ds.read().astype("float32") / pair["hr_scale"]
                if not np.array_equal(mask, ds.dataset_mask() > 0):
                    raise ValueError(f"{tile}: stored HR validity does not replay")
            rows["stored"].update(
                status="ok", **score.metrics(stored, raw_detail, mask, target, folds)
            )
        for d in dict.fromkeys(m[1] for m in subset):
            group = [m for m in subset if m[1] == d]
            try:
                reduce = operator(d, shape, aligned, visible, train)
                projected = reduce(aligned)
            except Exception as exc:
                for m in group:
                    _error(rows["/".join(m)], exc)
                continue
            for mapper in dict.fromkeys(m[2] for m in group):
                jobs = [m for m in group if m[2] == mapper]
                tic = time.perf_counter()
                try:
                    mapping = radio.fit(projected, visible, train, mapper)
                    if mapping["method"] != mapper:
                        raise ValueError("Insufficient fit support")
                    mapped = radio.apply(aligned, mapping).astype("float32", copy=False)
                except Exception as exc:
                    for m in jobs:
                        _error(rows["/".join(m)], exc)
                    continue
                map_time = time.perf_counter() - tic
                for m in jobs:
                    row = rows["/".join(m)]
                    tic = time.perf_counter()
                    try:
                        out = mapped
                        if m[3] != "none":
                            out, _ = feedback.refine(
                                mapped, visible, train, m[3], reduce, hr_valid=mask
                            )
                        row.update(
                            status="ok",
                            align_s=elapsed,
                            calibrate_s=map_time + time.perf_counter() - tic,
                            matches=diag.get("matches"),
                            inliers=diag.get("inliers"),
                            **score.metrics(out, raw_detail, mask, target, folds),
                        )
                        if save_to is not None:
                            rel = (
                                Path("targets")
                                / row["variant"]
                                / (source.key(tile) + ".tif")
                            )
                            encoded, _ = pipeline.encode_hr(out, mask)
                            digest = pipeline.write_cog(
                                save_to / rel,
                                encoded,
                                rasterio.Affine(*pair["hr_transform"]),
                                pipeline.COMMON,
                                mask,
                                1 / pipeline.HR_SCALE,
                            )
                            row.update(target_path=str(rel), target_sha256=digest)
                    except Exception as exc:
                        _error(row, exc)
    return list(rows.values())


def _tile(job):
    root, run, out, tile, methods, consistency, rotation, save = job
    cv2.setNumThreads(1)
    path = out / "scenes" / (source.key(tile) + ".json")
    if path.exists():
        rows = json.loads(path.read_text())
        if not save or all(
            (out / r["target_path"]).is_file()
            and source.digest(out / r["target_path"]) == r["target_sha256"]
            for r in rows
            if r["status"] == "ok" and r["variant"] not in ("original", "stored")
        ):
            return rows
    rows = evaluate(
        root, run, tile, methods, consistency, rotation, out if save else None
    )
    if any(r["status"] == "pending" for r in rows):
        raise RuntimeError(f"Incomplete method list for {tile}")
    source.atomic_bytes(path, json.dumps(pipeline.safe(rows), allow_nan=False).encode())
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--name", required=True, help="New benchmark name, or the same name to resume"
    )
    parser.add_argument(
        "--run", help="Baseline experiment to read instead of the default build"
    )
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument(
        "--tiles", nargs="+", help="Explicit IDs within the split, overriding --limit"
    )
    parser.add_argument(
        "--save-targets",
        action="store_true",
        help="Keep candidate HR COGs in this benchmark directory",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--rotation",
        type=int,
        choices=range(5),
        default=0,
        help="Rotate spatial blocks between fit, tuning and scoring roles",
    )
    parser.add_argument(
        "--fusion",
        nargs="+",
        default=["published"],
        choices=["published", *bench_fusion.METHODS],
        help="SPOT source to use before registration and calibration",
    )
    parser.add_argument(
        "--consistency",
        action="store_true",
        help="In-sample diagnostic only. Allow corrections to see scoring pixels.",
    )
    parser.add_argument(
        "--split", choices=("train", "val", "test", "unknown", "all"), default="train"
    )
    parser.add_argument(
        "--geometry",
        nargs="+",
        default=["fixed"],
        choices=["bounds", "fixed", "refit", "superglue", *geo.METHODS],
    )
    parser.add_argument(
        "--operator",
        nargs="+",
        default=["area", "psf"],
        choices=["area", "psf", "mtf", "opensr", "adaptive"],
    )
    parser.add_argument(
        "--mapping", nargs="+", default=list(radio.METHODS), choices=radio.METHODS
    )
    parser.add_argument(
        "--feedback",
        nargs="+",
        default=["none"],
        choices=["none", *(m for m in feedback.METHODS if m != "identity")],
    )
    args = parser.parse_args(argv)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if args.workers < 1 or args.limit < 1:
        parser.error("Use positive limits and worker counts")
    if args.consistency and args.geometry != ["fixed"]:
        parser.error("Consistency checks use fixed geometry so only radiometry changes")
    root = args.root.expanduser().resolve()
    run = run_root(root, args.run)
    run_root(root, args.name)
    out = root / "benchmarks" / args.name
    if out.resolve() != out:
        parser.error("Use a non-symlinked benchmark directory")
    scenes = source.catalogue(root / "cache")
    tiles = [
        t
        for t in source.ids(scenes)
        if args.split == "all" or scenes[t][0]["split"] == args.split
    ][: args.limit]
    if args.tiles:
        tiles = list(dict.fromkeys(args.tiles))
        if any(
            t not in scenes
            or (args.split != "all" and scenes[t][0]["split"] != args.split)
            for t in tiles
        ):
            parser.error("Unknown tile or tile outside requested split")
    elif len(tiles) != args.limit:
        parser.error(f"Only {len(tiles)} tiles in this split")
    missing = [t for t in tiles if not pipeline.checkpoint(run, t).exists()]
    if missing:
        parser.error(
            f"Waiting for {len(missing)} baseline pairs, including {missing[0]}"
        )
    methods = combinations(
        args.geometry, args.operator, args.mapping, args.feedback, args.fusion
    )
    config = dict(
        tiles=tiles,
        split=args.split,
        run=args.run,
        methods=[list(m) for m in methods],
        baseline_digest=hashlib.sha256(
            "".join(source.digest(pipeline.checkpoint(run, t)) for t in tiles).encode()
        ).hexdigest(),
        protocol=1,
        consistency=args.consistency,
        rotation=args.rotation,
        save_targets=args.save_targets,
    )
    if any(f != "published" for f in args.fusion):
        natives = [
            source.native_path(root / "cache", t, kind)
            for t in tiles
            for kind in ("pan", "rgbn")
        ]
        if not all(path.exists() for path in natives):
            parser.error(
                "Missing native SPOT files. Finish download --include-native first"
            )
        config["native_digest"] = hashlib.sha256(
            "".join(source.digest(path) for path in natives).encode()
        ).hexdigest()
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    spec = out / "config.json"
    if spec.exists():
        old = json.loads(spec.read_text())
        old.setdefault("consistency", False)
        old.setdefault("rotation", 0)
        old.setdefault("save_targets", False)
        if old != config:
            parser.error("Benchmark name already used with different pairs or methods")
    source.atomic_bytes(spec, json.dumps(config, indent=2).encode())
    print(f"{len(tiles)} scenes × {len(methods)+2} variants", flush=True)
    jobs = [
        (root, run, out, t, methods, args.consistency, args.rotation, args.save_targets)
        for t in tiles
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(_tile, jobs), 1):
            rows.extend(result)
            if i == 1 or i % 10 == 0 or i == len(tiles):
                print(
                    f"{i}/{len(tiles)} scenes, {sum(r['status']!='ok' for r in rows)} unsuccessful variants",
                    flush=True,
                )
    from .bench_report import summarize

    summarize(rows, out)


if __name__ == "__main__":
    main()
