# WorldStrat SISR

[Explore the comparisons](https://simon-donike.github.io/worldstrat-sisr/) · [Matching benchmarks](BENCHMARKS.md) · [Original WorldStrat project](https://worldstrat.github.io/) · [Source data](https://doi.org/10.5281/zenodo.15382551) · [Citation and credits](#citation-and-credits)

**Single-image super-resolution for real Sentinel-2 observations.** This adaptation of [WorldStrat](https://worldstrat.github.io/) pairs one unchanged Sentinel-2 Level-2A image with an aligned, color-matched SPOT target. We compare all 16 revisits for each of the 3,928 scenes in WorldStrat v1.1. The input retains the blur, noise and spectral response a model will encounter when it runs on Sentinel-2 imagery.

The [gallery](https://simon-donike.github.io/worldstrat-sisr/#compare) shows eight handpicked training pairs across eight landscapes. Each pair passed every quality check, with acquisitions at most one day apart and a median residual shift below 0.15 Sentinel-2 pixels. The previews use [local color transfer and back-projection](BENCHMARKS.md#back-projection). Because the input supplies the target’s coarse color, agreement at 10 m cannot establish accuracy at 1.5 m.

The repository contains processing code, tests, aggregate measurements and a small set of WebP previews. Run the pipeline to create the full dataset locally. All source files come from the original providers. The pipeline has no upload step.

**Experimental baseline.** The current build preserves the original Sentinel-2 values and calibrates SPOT separately for each pair. The [benchmark suite](BENCHMARKS.md) tests other registration, fusion, optical and color corrections, including SuperGlue, OpenSR, histogram matching and back-projection. Running a benchmark leaves the baseline intact. A final processing method has yet to be selected.

The release contains full scenes. The number of LR pixels varies with the original geographic grid. A 157 × 159 input and a 1,054 × 1,054 target can cover the same footprint. Use the recorded transforms or the loader to match crops.

| Asset | Data | Stored values |
|---|---|---|
| `lr` | 12 Sentinel-2 L2A bands on the supplied nominal 10 m grid | Float32 reflectance, unchanged |
| `hr` | Pansharpened SPOT 6/7 on a nominal 1.5 m grid, matched to red, green, blue and NIR | UInt16 divided by 10,000 |
| `qa` | Aligned bit mask on the LR grid | UInt8, zero for clear overlap |

The HR product combines native 6 m multispectral observations with 1.5 m panchromatic detail. Its four channels approximate Sentinel-2 B04, B03, B02 and B08. SPOT has no measured equivalents for the other eight channels. The same LR observation used as the model input also informs target calibration, which matters when interpreting benchmark scores.

## Baseline measurements

The local v1.0.2 build selected one visit for every scene. In 3,918 of 3,928 scenes the encoded HR target had lower four-band mean absolute error against the observed Sentinel-2 image than the uncorrected SPOT values did.

| Median across scenes | Before | After | Measured scenes |
|---|---:|---:|---:|
| Local residual shift in LR pixels | 0.650 | 0.223 | 3,813 |
| Spectral angle on the LR-scale proxy | 3.891° | 2.576° | 3,928 |
| MAE after area averaging the actual pixels | 0.04243 | 0.01699 | 3,928 |

These are descriptive measurements on the chosen visits. The actual-pixel comparison includes fit regions. **427 pairs passed all quality checks**, including 344 train, 38 validation, 39 test and six unassigned scenes. The other 3,501 remain available with flags. The one-HR-pixel median shift criterion flagged 2,907 pairs, including cases with no reliable measurement. The manifest also identifies 165 scenes with footprints intersecting a different split or an unassigned area. Check these fields before designing an evaluation.

## Build locally

Install [uv](https://docs.astral.sh/uv/), then run from the project directory. The lockfile includes CPU PyTorch for Linux. There is no training step or dependence on a GPU. Choose a writable location for the data, for example

```bash
export WORLDSTRAT_ROOT="$HOME/data/worldstrat-sisr"
uv sync --locked
uv run worldstrat-sisr download --include-native --workers 8
uv run worldstrat-sisr verify-sources
uv run worldstrat-sisr build --workers 6
uv run worldstrat-sisr validate --replay
uv run worldstrat-sisr report
```

Without `WORLDSTRAT_ROOT` the default location is `/work2/data/worldstrat-sisr`. Use `--root /path/to/data` to override either location for a single command. Allow about 60 GB of downloads and 120 GB of working space for the source cache, one release and indexes. Additional runs need space for their own derived assets.

The downloader uses HTTP byte ranges, pinned ZIP64 central directories and member CRCs. It skips L1C, the raw Airbus archive and display previews. `download` gets everything needed for this alignment method. `download-native` adds the separate panchromatic and multispectral TIFFs for alternative registration and fusion. Use `verify-sources --pairs-only` if you skip the native products.

For a reproducible pilot, add `--limit 64` to each download, verification, build and validation command. A full run can reuse pilot checkpoints. To overlap network and CPU work, start `build --follow` after the metadata and model have arrived. It waits up to 30 minutes without progress. Rerun an interrupted command to resume. The manifest is finalized only after every requested tile has a checkpoint.

### Reuse the originals

The original files stay in `cache/` after publication. `verify-sources` works offline. It checks every source file against the original archive directory and writes `cache/sources.parquet`, keyed by tile. Paths are relative to the cache. Each row includes the acquisition dates, geographic bounds, original filenames, local paths and SHA-256 digests. The ZIP container for each Sentinel-2 scene is repacked, preserving its member names and uncompressed bytes.

| Column | Contents |
|---|---|
| `s2` | All 16 Sentinel-2 L2A visits, masks, angles and metadata in a per-tile ZIP |
| `s2_visits` | Paths inside the ZIP in revisit order, 1 through 16 |
| `s2_members` | Every original ZIP member for that scene |
| `spot` | Original 1.5 m pansharpened SPOT TIFF |
| `pan` | Original 1.5 m SPOT panchromatic TIFF |
| `rgbn` | Original 6 m SPOT multispectral TIFF |

Use the source bounds when opening the original SPOT rasters. Their embedded transforms can be identity matrices. To inspect an original observation and its native counterparts by tile ID, run

```python
from zipfile import ZipFile
import pandas as pd
import rasterio
from rasterio.io import MemoryFile
from worldstrat_sisr.cli import DEFAULT_ROOT

cache = DEFAULT_ROOT / "cache"
scene = pd.read_parquet(cache / "sources.parquet").set_index("tile").loc["Landcover-730059"]
with ZipFile(cache / scene.s2) as visits:
    with MemoryFile(visits.read(scene.s2_visits[0])) as mem, mem.open() as src:
        first_visit = src.read()
with rasterio.open(cache / scene.pan) as src:
    pan = src.read(1)
with rasterio.open(cache / scene.rgbn) as src:
    multispectral = src.read()
```

### Try another alignment

To compare methods on an existing baseline without rebuilding all 16 visits, run

```bash
uv run worldstrat-benchmark --name trial-colors --limit 16 --operator area psf \
  --mapping affine histogram multiscale quadratic coarse_multiscale
```

See the [benchmark protocol and results](BENCHMARKS.md) for masked evaluation, paired comparisons, optional dependencies and full-resolution experimental outputs.

Give each experiment a new name. The following commands read the existing source cache and write separate checkpoints, rasters, indexes, QA reports and an offline exhibit under `experiments/trial-01/`. They leave the main release and other experiments intact.

```bash
uv run worldstrat-sisr build --run trial-01 --limit 64 --workers 6
uv run worldstrat-sisr validate --run trial-01 --limit 64
uv run worldstrat-sisr report --run trial-01
uv run worldstrat-sisr site --run trial-01
```

Use `--force` on a build to replace the derived outputs of that run after changing the code. Without it, a matching processing version and file checksums allow a scene to be skipped. A smaller subset requires a separate run if a larger manifest already exists.

### Read a pair

```python
from worldstrat_sisr.cli import DEFAULT_ROOT
from worldstrat_sisr.dataset import WorldStratSISR, read_pair

root = DEFAULT_ROOT / "release"
ds = WorldStratSISR(root, split="train", quality_only=True)
sample = ds[0]
print(sample["id"], sample["lr"].shape, sample["hr"].shape)
crop = read_pair(root, ds.metadata.iloc[0], window=(8, 8, 96, 96))
```

The PyTorch interface returns CHW float tensors in reflectance units, `qa` and `hr_valid`. The NumPy interface accepts an LR window in row, column, height, width order. The loader maps both window edges to the nearest HR pixel edge without interpolating. Use single examples or a custom collator because crop dimensions can vary by one pixel. LR band order is B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12. NumPy indices `[3, 2, 1, 7]` select RGBN.

### Interpreting the release

The portable `release/` directory is a local build product. Its dataset card describes two Parquet configurations. Load the `pairs` index, filter its `split` column, and open the relative GeoTIFF paths with Rasterio. The WebP images in `docs/` are display previews only.

- `metadata.parquet` and `metadata.jsonl` contain one row per selected pair. `revisits.parquet` includes the full candidate table, original sidecars, ranking, measurements and selection flags.
- `lr/`, `hr/` and `masks/` contain Zstandard-compressed Cloud-Optimized GeoTIFFs. QA values combine bits 1 (invalid LR), 2 (cloud), 4 (shadow) and 8 (insufficient HR support). Use the HR file's internal mask for exact valid edges.
- `checksums.sha256` covers the release assets. The offline report is in `reports/index.html`. The validator checks SHA-256, band counts, storage types, common bounds, CRS, COG layout and one selected revisit per tile. Add `--replay` with the original cache available to compare every LR sample with the selected source and reconstruct each HR raster and validity mask from its recorded transform and radiometric coefficients.
- The official split table contains duplicates. We retain all source labels, collapse identical assignments, and leave the 38 missing and 11 conflicting IDs unassigned. This gives 3,109 train, 387 validation and 383 test scenes. Inspect `cross_split_overlap_ids` for intersecting footprints.
- `cache/` holds source tiles, the cloud model and restart records. Keep it separate from the release. Regenerating the before-and-after exhibit needs the original SPOT tiles.

## Processing and limitations

1. **Mask and compare.** Use dataMask, CLM, CLP and scene classification where available. For scenes without SCL, use the checksum-pinned [CloudSEN12 L2A](https://huggingface.co/isp-uv-es/cloudsen12_models) model for cloud and shadow masking only. Expand exclusions before fitting. Check dates against per-revisit metadata.
2. **Register each revisit independently.** Recover SPOT placement from the published bounds and check them against the LR transform. Compare an area-averaged, low-pass SPOT proxy with the four common LR channels. Phase correlation gives a coarse displacement. Local template matches and parabolic peak interpolation give subpixel control points. Fit translation, then test bounded affine and smooth local corrections on separate check windows. Reject corrections that lose image correlation. Apply the accepted transform once to the full HR grid, marking invalid borders.
3. **Fit the radiometry per scene.** Select additional blur for each band using the fit regions. Compare robust gains, affine fits and a monotone quantile transfer on spatial blocks. Reserve separate blocks for reporting spectral angle, errors and global SSIM. An uncalibrated DN divided by 10,000 is a numerical baseline. Unknown sensor response, seasonal change and terrain can limit the fit. Weak or unavailable fits are flagged. The HR encoding preserves values above 1.0 on bright surfaces. Values outside the UInt16 range [0, 6.5535] are clipped and counted in `clipped_fraction`.
4. **Select the pair.** Give priority to candidates passing all quality checks. Rank the remainder using clear overlap, absolute date gap, spectral angle, residual shift and correlation, with penalties for uncertain estimates. Break ties with date gap and revisit index. A fully obscured scene can have no defensible image correction. Its best available pair remains auditable and excluded from the recommended subset.

`quality_pass` requires reliable spatial and spectral estimates, at least 90% clear overlap, a date gap of at most 40 days, median residual at most 1 HR pixel, 90th percentile residual at most 0.5 LR pixels and mean spectral angle at most 2°. Missing measurements fail the relevant checks. Reported alignment metrics describe the matched LR-scale proxy and held-out control regions. They are relative to the chosen Sentinel-2 image and do not establish absolute positioning accuracy. Revisit selection uses these diagnostics, so they are not independent estimates of model performance.

For a check on the encoded pixels, compare `area_mae_before` with `area_mae_after`. The pipeline reduces both the original SPOT image (DN divided by 10,000) and the saved target to LR by area averaging, then compares each to the same four observed bands over common clear support. The `area_rmse_*` and `area_sam_deg_*` columns use that same support. These descriptive measurements include fit regions and use no fitted blur.

`warp_matrix` is a row-major forward affine from the SPOT proxy to the Sentinel-2 pixel-centre grid. Positive x points right and positive y down. `inverse_field_lr`, when present, is a flattened 9 × 9 × 2 field of additional inverse displacements in LR pixels. `dx_lr` and `dy_lr` report the central correction. `radiometry_json` preserves the replayable coefficients or lookup table. This workflow adapts ideas from [SEN2NEON](https://doi.org/10.1109/LGRS.2026.3703947), [SEN2NAIP](https://doi.org/10.1038/s41597-024-04214-y) and [SEN2VENµS](https://doi.org/10.3390/data7070096).

## Exhibit and tests

```bash
uv run pytest -q
uv run worldstrat-sisr site
```

Use the [interactive comparison site](https://simon-donike.github.io/worldstrat-sisr/) or open [docs/index.html](docs/index.html) in a browser from a local checkout. The comparison tool loads WebP previews on demand and works offline. To regenerate it, use a completed build and its source cache. Append `--benchmarks` after generating the [benchmark comparisons](BENCHMARKS.md#reproduce-the-experiments) to include the experimental charts. The eight examples are handpicked training scenes that passed the baseline checks. The before-and-after statistics cover the indexed baseline. Each experimental chart states its own sample size.

## Citation and credits

Julien Cornebise, Ivan Oršolić and Freddie Kalaitzis created **WorldStrat**. Please cite their paper and the dataset version when using these pairs. [Download BibTeX](docs/worldstrat.bib).

- [Open High-Resolution Satellite Imagery: The WorldStrat Dataset – With Application to Super-Resolution](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a6fe99561d9eb9c90b322afe664587fd-Abstract-Datasets_and_Benchmarks.html). NeurIPS 2022, Datasets and Benchmarks Track.
- [WorldStrat v1.1](https://doi.org/10.5281/zenodo.15382551). Zenodo, June 2025. This pipeline reads the SPOT and Sentinel-2 L2A archives, metadata, official splits and license from this version. See also the [original 2022 release](https://doi.org/10.5281/zenodo.6810792) and [upstream repository](https://github.com/worldstrat/worldstrat).

**Imagery and previews.** SPOT imagery includes material © Airbus DS 2013–2021, distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). SPOT derivatives, including the paired targets and their previews, are for non-commercial use. Contains modified Copernicus Sentinel data 2017–2022, processed by Sentinel Hub. WorldStrat distributes Sentinel-2 imagery and labels under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The previews use resampling, registration, radiometric correction, display stretches, cropping, edge overlays and WebP compression. The original source terms are in [WorldStrat LICENSE.txt](https://zenodo.org/records/15382551/files/LICENSE.txt).

**Cloud masking.** When SCL is absent the pipeline uses [CloudSEN12 L2A model weights](https://huggingface.co/isp-uv-es/cloudsen12_models) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See Aybar et al., [CloudSEN12](https://doi.org/10.1038/s41597-022-01878-2) and [annotation quality study](https://doi.org/10.1109/IGARSS52108.2023.10282381). The weights are downloaded locally.
