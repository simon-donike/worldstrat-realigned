# Development tools

Use [main](https://github.com/simon-donike/worldstrat-realigned/tree/main) for the released loader and documentation. This branch also includes the exploratory methods, optional dependencies, figure generators and aggregate tables. The [historical comparisons](BENCHMARKS.md) use the v1.0.2 baseline. Rebuilding with v1.1.0 can change the selected visits.

## Setup

```bash
uv sync --locked
export WORLDSTRAT_ROOT="$HOME/data/worldstrat-realigned"
uv run pytest -q
```

The [build guide](https://simon-donike.github.io/worldstrat-realigned/handbook/guide.html) describes source downloads and baseline generation. Keep the original cache for verification and rendering.

## Compare methods

Run `bash scripts/benchmarks.sh core` after building the baseline. Optional methods require the separate SuperGlue or degradation requirements. Native fusion needs the original PAN and multispectral files. The tables in `results/` contain aggregate metrics only.

## Preview images

```bash
uv run python tools/preview/build_gallery.py --baseline-only --output dist/gallery
uv run python tools/preview/readme_figures.py --release "$WORLDSTRAT_ROOT/release"
uv run python scripts/build_handbook.py
```

The other figure generators in `tools/preview/` cover the overview, selection, image lab and outcomes. Run each with `--help` for details.

## Verify and package a complete baseline

```bash
uv run worldstrat-realigned validate --replay
uv run python scripts/prepare_release.py --release "$WORLDSTRAT_ROOT/release" --output distribution/v1.1.0 --archive
(cd distribution/v1.1.0/huggingface && sha256sum --quiet -c checksums.sha256)
(cd distribution/v1.1.0/zenodo && sha256sum -c worldstrat-realigned.zip.sha256)
```

This creates a directory of rasters, three Parquet files, checksums and notices, plus a ZIP64 archive of the same files. The script runs offline. Keep [the component licenses and disclaimer](NOTICE.md) with the data.
