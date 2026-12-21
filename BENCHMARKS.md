# Matching SPOT targets to unchanged Sentinel-2 inputs

Every experiment keeps the selected WorldStrat Sentinel-2 L2A image intact. The runner reads the original ZIP member, verifies its SHA-256 and compares all 12 decoded bands with the stored LR raster. Only the SPOT target changes. The comparative measurements use red, green, blue and near infrared, corresponding to Sentinel-2 B04, B03, B02 and B08.

These are exploratory processing experiments. The baseline uses the full scene to select one of 16 visits. Many experiments also reuse its geometry. A lower error indicates closer agreement with that observation at its own resolution. It does not establish true 1.5 m surface reflectance or predict the performance of a super-resolution model.

## Back-projection

The [scene explorer](https://simon-donike.github.io/worldstrat-sisr/#compare) shows the **luma** experiment by default. It takes local color from the selected Sentinel-2 observation and fine brightness variations from registered SPOT. The **Back-projection** tab compares this target to the previous v1.0.2 calibration, using one display stretch for the entire scene. The **Footprints** tab compares the spatial warp against fixed Sentinel-2 edges. Its diagram magnifies displacements by the indicated factor. The arrow shows the forward correction at the scene center. A field of local displacements can move different edges by different amounts.

### Which version looks closest?

We compared three per-image solvers on the same 128 randomly sampled training scenes, with identical observations, masks, registration and UInt16 encoding. The table gives medians of scene scores. The four-band error and angle use area averages of the decoded targets. The two RGB scores compare high-resolution samples to bilinearly interpolated Sentinel-2, using every third row and column where every contributing pixel is clear. That comparison favors matching visible color and can reward smoothing. The final two columns check whether the direction and magnitude of single-pixel differences remain similar to the previous SPOT target.

| Target | Four-band MAE | Angle | RGB MAE | RGB angle | Detail cosine | Detail norm ratio |
|---|---:|---:|---:|---:|---:|---:|
| Previous calibration | 0.0165199 | 2.3621° | 0.01615 | 1.923° | 1.000 | 1.000 |
| Area transpose | 0.0000184 | 0.0071° | 0.01061 | 1.169° | 0.899 | 1.010 |
| Smooth residual | 0.0000033 | 0.0014° | 0.01019 | 1.128° | **0.949** | 0.966 |
| **Local color + back-projection** | **0.0000033** | **0.0013°** | **0.00873** | **0.842°** | 0.935 | 0.847 |

We prioritized the visible color match. The smooth residual option preserves more SPOT contrast. These are **in-sample consistency checks**. Both the correction and the score use the selected input. A temporal change, registration error or missed cloud can transfer into the HR target. Keep the original QA flags and evaluate independent detail and geolocation separately. The [guarded experiments](#what-the-experiments-found) below address a different question by withholding regions during fitting.

### Full-scene results

On all **3,928 scenes**, the decoded local-color targets had lower four-band MAE and lower spectral angle than the previous targets on the same clear pixels. The selected visits and the LR and QA file hashes agree with the baseline for every pair. The comparison covers 91,769,234 clear LR locations. Medians give each scene equal weight.

| Metric | Baseline | Projected |
|---|---:|---:|
| Area-averaged RGBN MAE | 0.0169905 | 0.0000033 |
| Area-averaged RGBN spectral angle | 2.5567° | 0.00134° |
| Detail cosine relative to baseline | 1 | 0.933 |
| Detail norm ratio relative to baseline | 1 | 0.858 |

**Limits of the correction.** 2,573 scenes reached the floating-point tolerance. Another 1,355 reached the 12-update cap. The 99th percentile of the saved per-scene MAE was 0.000009. Ten scenes still exceeded 0.1° and two exceeded 1°. In those two scenes, more than 99% of clear pixels with angles above 1° had a band at or below 0.0001 reflectance. Angles are sensitive to small absolute changes in such dark spectra. Detail cosine was below 0.8 on 309 scenes. The target can look substantially different from the source there. Inspect the flags and `projection_detail_cosine` before using those targets.

### Reproduce the projected pairs

Start with the complete baseline and its original source cache. The first command reproduces the [sample comparison](results/projection.csv). The next two generate a separate, loader-compatible release and replay every projected pixel from the original observations.

```bash
OPENBLAS_NUM_THREADS=1 uv run python scripts/compare_projection.py --limit 128
uv run worldstrat-sisr project --run backprojection --method luma --workers 8
uv run worldstrat-sisr validate --run backprojection --replay --workers 8
uv run worldstrat-sisr site --projection-run backprojection --benchmarks \
  --scenes Landcover-770555 Landcover-750496 Landcover-613267 Landcover-46368 Landcover-1832865 Landcover-260028
```

Omit `--benchmarks` if you have not run the guarded comparisons. Point the loader to `DEFAULT_ROOT / "experiments" / "backprojection" / "release"`. For a pilot, use a fresh name and pass the same `--limit` to projection and validation. The comparative exhibit requires both releases to contain the same scene IDs. Each named experiment resumes from completed checkpoints, verifies asset hashes and retains the original visit choices, LR rasters, QA masks and split labels. Only the HR samples change. A full projected copy needs roughly 31 GiB of extra storage.

### What changes in the solver?

We adapted the unblurred [OpenSR-model correction](https://github.com/ESAOpenSR/opensr-model/blob/84c060caba313227faaf5f17790df7cdb992eaf6/opensr_model/spectral_correction.py) to unequal fractional scales. Let `D` be area averaging from the native SPOT grid to the Sentinel-2 grid. Each update adds the transpose of the masked difference `y − D(x)`, scaled by the HR/LR pixel count ratio. At an integer scale this spreads the residual evenly across the matching block. At fractional scale an HR pixel receives contributions from up to four adjacent LR cells.

- `adjoint` starts with the stored baseline and uses only that update.
- `smooth` starts with a smooth correction. It solves for a bicubic field whose area averages reproduce the clear residual and have zero change on excluded cells before clipping. This reduces visible block boundaries.
- `luma` first modulates the interpolated clear Sentinel-2 RGB colors by the ratio of SPOT mean RGB brightness to its interpolated area average. We add 0.02 to both brightness terms to stabilize dark areas. Masked LR colors are replaced by baseline averages before interpolation. NIR retains its separate SPOT initialization. We then apply the same smooth step and iterate on all four bands.

Every iteration fixes invalid HR pixels at zero and limits values to the representable range of 0 to 6.5535. Only finite observations where `qa == 0` enter the residual. Smooth fields can extend into masked areas, which remain flagged. We stop at masked RMSE ≤ 0.000002 or 12 updates. Rounding to 0.0001 reflectance steps and clipping can leave residual error. The manifest records `projection_steps`, `projection_converged`, `projection_float_rmse`, per-band errors and the baseline hashes. All reported target scores use the decoded UInt16 samples. The separate `area_*` diagnostics retain the baseline's stricter common support with raw SPOT.

## What the experiments found

On **128 fresh validation footprints** the coarse quadratic correction with multiscale residuals lowered mean absolute error on 127 scenes and spectral angle on all 128 compared with the robust affine control. Across scenes, median MAE fell from **0.01423 to 0.01081** and median spectral angle from **2.287° to 1.604°**. The median paired MAE change was −0.00207, with a 95% tile bootstrap interval of −0.00279 to −0.00190. Median detail cosine was 0.9970 and the median detail norm ratio was 1.060. This method kept the direction of local differences close to the SPOT reference while increasing their overall magnitude. The result is conditional on the baseline warp and chosen visit. See the [confirmation protocol](#separate-confirmation-cohort).

We tested **254 distinct combinations** across the guarded training and validation grids. Of these, 143 ran on the 256-scene training cohort. We also ran a 122-combination grid on 64 of those scenes and a 36-combination grid on 64 validation scenes. Some combinations repeat across grids. Counts exclude the original and stored images and the per-scene selector. The baseline files still use the original processing pipeline.

| Method on the 64 validation scenes | Median four-band MAE ↓ | Median spectral angle ↓ | HR detail cosine ↑ |
|---|---:|---:|---:|
| Robust affine control | 0.01305 | 2.088° | 1.0000 |
| Histogram matching | 0.01404 | 1.989° | 0.9655 |
| Quadratic applied at full resolution | 0.01028 | 1.630° | 0.9563 |
| Coarse quadratic + multiscale residuals | **0.00959** | 1.587° | 0.9962 |
| Same correction fitted with extra blur | 0.00995 | **1.575°** | 0.9983 |
| Per-scene choice by tuning MAE | 0.00980 | 1.620° | 0.9912 |

The validation values above are medians of five-rotation scene means. With registration fixed, the coarse correction lowered MAE on all 64 scenes. Its median paired change was −0.00218 reflectance units, with a 95% bootstrap interval of −0.00280 to −0.00187. This differs from subtracting the two column medians. We used the first rotation to inform method development and conducted a [separate confirmation](#separate-confirmation-cohort).

**Spatial checks.** Among 256 training scenes, ECC translation succeeded on 245, regularized optical flow on 244, SuperGlue on 203 and SIFT on 157. The [site](https://simon-donike.github.io/worldstrat-sisr/#study) shows a common subset of 144 scenes with measurable shifts for all seven displayed approaches. Median residuals on that subset were 0.71 LR pixels from published bounds, 0.24 with optical flow, 0.27 with ECC translation and 0.36 with SuperGlue. These comparisons hide the same pixels from each matcher.

**Native SPOT fusion.** Over 248 training tiles shared by five methods, bilinear 6 m upsampling produced low MAE (0.00788) but very little agreement with the published fine detail (cosine 0.257). High-pass PAN injection scored 0.00825 and 0.953. A local PAN ratio scored 0.00852 and 0.960. The published pansharpened product with the same coarse color correction scored 0.00945 and 0.997. The fusion runs were exploratory and separate from the 128-scene confirmation.

The additive `native_detail` method replaced the coarse component of the published SPOT image with native multispectral color after matching per-band medians. It scored on only 159 of 256 tiles. Subtraction can produce zeros in dark regions, which the validity check treats as missing coverage. The bounded multiplicative alternative `native_ratio` scored on 255 tiles. The pure MAE selector frequently chose blurred 6 m inputs in this grid. Use the detail and coverage columns alongside error when comparing SISR targets.

**OpenSR and feedback.** Combining SuperGlue, OpenSR, coarse color correction and damped back-projection produced a median MAE of 0.01107 on 52 of 64 training tiles in the smaller grid. With all clear pixels available to corrections, multiscale color plus inverse cubic projection reached 0.000014 MAE on 255 tiles, but detail cosine fell to 0.952. The same inverse update has virtually no effect inside withheld blocks. The tiny in-sample error mostly measures how well we can reproduce the given input.

### Download aggregate results

The CSVs contain aggregate statistics only. Each row includes the number attempted, usable scene counts, metric coverage, a baseline digest, paired intervals and individual band errors. The failure count is `attempted - ok`. The control for all paired deltas is `fixed/area/affine/none`.

- [Training grids](results/train.csv) and [smaller combinations grid](results/factorial.csv)
- [Exploratory validation](results/validation.csv) and [fresh confirmation](results/fresh.csv)
- **In-sample only** — [iterative feedback](results/consistency-train.csv) and [cubic projection](results/cubic-consistency-train.csv)

## Reproduce the experiments

Follow the [build instructions](README.md#build-locally) first. These commands use the same local `WORLDSTRAT_ROOT` and do not upload imagery. For a small trial after a full baseline build, run

```bash
uv run worldstrat-benchmark --name my-trial --limit 16 --workers 4 \
  --geometry fixed ecc_translation dense_local --operator area adaptive \
  --mapping affine histogram multiscale quadratic --feedback none backprojection
```

The runner crosses the supplied lists. Each name identifies a resumable experiment in `benchmarks/NAME/`. It verifies the ordered baseline checkpoint digest and rejects a different grid under the same name. Use a new name after changing algorithms or dependencies. The `--run` option reads a separate baseline from `experiments/NAME/`. Use `--split all --tiles Landcover-770555` for one scene. The split defaults to train. A partial build must contain every selected tile.

```bash
bash scripts/benchmarks.sh core
bash scripts/benchmarks.sh native
bash scripts/benchmarks.sh consistency
bash scripts/benchmarks.sh validation
```

For SuperGlue and OpenSR on Linux, use the separate CPU environment below. Set `PYTHON_BIN` to an environment's Python and `WORKERS` to the desired worker count. The first SuperGlue run downloads the public pretrained checkpoint, or set `WORLDSTRAT_SUPERGLUE_MODEL` to a local Transformers model directory.

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/worldstrat-options"
uv sync --locked --no-dev
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" \
  --index https://download.pytorch.org/whl/cpu --no-deps 'torchvision==0.24.1+cpu'
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" \
  -r requirements-degradation.txt -r requirements-superglue.txt
PYTHON_BIN="$UV_PROJECT_ENVIRONMENT/bin/python" WORKERS=2 bash scripts/benchmarks.sh optional
unset UV_PROJECT_ENVIRONMENT
bash scripts/benchmarks.sh compare
uv run python scripts/confirmation.py
uv run python scripts/aggregate_results.py
```

The standalone OpenSR training sweep ran with PyTorch 2.10, torchvision 0.25, NumPy 2.4 and OpenCV 4.11. The joint grid and the installation above use the project environment with PyTorch 2.9.1, torchvision 0.24.1, NumPy 2.2 and OpenCV 4.12. We compare repeated control scores before merging runs.

Inspect `failures.csv` for unavailable packages or model weights. A failed matcher is counted as a failure even if another method succeeded. To keep the candidate targets for visual inspection, pass `--save-targets` on a fresh grid or run `bash scripts/benchmarks.sh examples` for the six illustrated scenes. This last command deliberately fits on all available clear pixels and writes 120 full-resolution diagnostic Cloud-Optimized GeoTIFFs across two grids, including the shared control in both. The benchmark directory contains their relative paths and checksums. The LR raster stays in the baseline.

## What changes in each experiment

A variant name has the form `geometry/operator/mapping/feedback`. A fusion method, when present, prefixes the geometry with `+`. The controls are the original SPOT DN divided by 10,000, the already calibrated `stored` baseline, and `fixed/area/affine/none` fitted on the current grid's fit blocks. The last of these is the default reference for paired comparisons.

| Stage | Available methods |
|---|---|
| Source | Published pansharpened SPOT, bilinear 6 m RGBN upsampling, additive high-pass 1.5 m PAN injection, local PAN-to-blurred-PAN ratio injection, or native RGBN with published SPOT high-frequency detail |
| Registration | Geographic bounds, fixed baseline warp, refitted baseline matcher, phase correlation, multiscale ECC translation or affine, SIFT and RANSAC, regularized Farnebäck flow, SuperPoint and SuperGlue with a robust similarity transform |
| Degradation | Area integration, fixed Gaussian blur (σ 0.52 LR pixels) after integration, Gaussian blur (σ 0.5 HR pixels) before integration, per-band adaptive blur, OpenSR optical degradation |
| Global color | Identity, mean and standard deviation, robust per-band affine, 128-point histogram transfer, slope-constrained 32-point transfer, regularized cross-band affine, covariance transport, variance-scaled robust multiband affine or quadratic response |
| Local color | Residuals smoothed at 2 or 15 LR pixels, multiscale residuals at 18, 7 and 2.5 pixels, coarse-scale multiband adjustments that retain per-band gains on fine SPOT texture |
| Feedback | None, additive or ratio updates globally or spatially, five damped smooth back-projection steps, five bounded normalized area-transpose updates, full or half-strength inverse cubic correction |

All coefficients, shifts and local fields are estimated per scene. No cross-scene training is performed. The coarse color variants fit a multiband response on degraded SPOT. They apply its difference from a per-band affine prediction at LR scale, then interpolate that difference to the HR image. The multiscale version also estimates residual surfaces using the fit pixels. The quadratic response uses four linear terms, their squares with linear tails and an intercept.

The area transpose uses fractional pixel overlaps separately on each axis. With an additional blur, it is an approximate update direction. The cubic inverse solves the separable area-average response of bicubic interpolation, with zero residual outside the fit support. Its correction is bounded to ±0.12 reflectance before weighting. Exact consistency can be lost at masked pixels, during clipping or on UInt16 encoding. The smooth and inverse methods can transfer real temporal changes, cloud contamination or LR artifacts to an HR target.

- [SuperGlue, Sarlin et al., CVPR 2020](https://arxiv.org/abs/1911.11763) uses the [outdoor model](https://huggingface.co/magic-leap-community/superglue_outdoor/tree/f4041f88aa6789c46558efaafc98316c6b58a382). Observe the [upstream terms](https://github.com/magicleap/SuperGluePretrainedNetwork/blob/master/LICENSE) when using these weights. The benchmark rejects insufficient matches and out-of-bounds warps.
- [ESA OpenSR degradation](https://github.com/ESAOpenSR/opensr-degradation) uses the deterministic per-band blur and reduction stage of `opensr-degradation==1.0.1`, with noise disabled. We area-resample SPOT to a 4× LR working grid to match the package's NAIPd scale. This is an optical approximation. The NAIP radiometry networks are unused.
- [WorldStrat sources, papers and imagery licenses](README.md#citation-and-credits) also apply to these experiments.

## Scoring and safeguards

1. **Keep the visit fixed.** Use the baseline's chosen Sentinel-2 observation for every method on a tile. The training sample follows a deterministic shuffle stratified by source and IPCC class. This deliberately gives uncommon categories more weight than their prevalence in the release.
2. **Hide LR values during fitting.** Divide each scene into 5 × 5 spatial blocks, 15 for fitting, five for tuning and five for scoring. Exclude image edges, block margins, invalid pixels, cloud and shadow. Fill withheld LR samples for feature extraction using only the visible fit values. Reject any transformation that loses even one tuning or scoring pixel. Fixed geometry and the stored baseline retain full-scene information from their original processing.
3. **Use common measurements.** Simulate the saved UInt16 target and reduce it to the LR grid by area averaging, irrespective of how a candidate was fitted. A second measurement uses the same fixed blur for every method. Report MAE, RMSE, signed bias, channel errors, spectral angle in degrees and an edge correlation. The residual shift comes from local template matches in scoring blocks with subpixel peak interpolation. Ambiguous or missing matches reduce coverage.
4. **Inspect texture.** Compare adjacent-pixel HR differences with those of uncorrected pansharpened SPOT under the same warp, including for `stored` and native fusion experiments. Cosine measures direction agreement and the norm ratio measures strength. A constant gain can preserve the cosine while changing contrast considerably. These statistics cannot detect every artifact or judge the warp itself.
5. **Compare like with like.** Pair results by tile. Negative median differences favor the candidate. For correlation the sign is reversed. The 95% intervals are percentile intervals from 1,000 tile bootstrap draws with seed 42. Nearby or overlapping footprints can be correlated. Intervals are exploratory and unadjusted for the number of methods examined.
6. **Choose without viewing the score block.** The optional per-scene selector minimizes tuning MAE among successful candidates, excluding `stored` and `original`. On the five-rotation validation sweep we select separately inside each rotation, average within each tile, and only then compute medians and bootstrap intervals. Incomplete tiles are excluded per method. The split is for exploration. The method rankings exclude all test scenes. One illustrative tile, `Landcover-770555`, belongs to the test split and was used for display, smoke tests and unranked in-sample examples.

The separate `--consistency` diagnostic exposes clear scoring pixels to radiometric fitting with the baseline warp held fixed. This measures how closely a target can be forced to reproduce its own LR input. The comparison tool rejects these runs. Use them to inspect artifacts and target leakage, never as independent accuracy estimates.

## Local outputs

- `benchmarks/NAME/config.json` stores the grid, tile order, split and baseline digest. `scenes/` holds resumable measurements. Per-scene visit numbers, LR digests, fit counts, errors and rejection reasons are in `measurements.parquet`.
- `summary.csv` provides medians and paired intervals. `selected_on_tune.parquet` records guarded choices only. Each run also writes a failure breakdown when applicable.
- `comparisons/NAME/` merges compatible runs, checks common observations, removes repeated controls and writes a combined `summary.csv`, `selections.parquet` and `per_scene.parquet`. Example usage is `uv run worldstrat-compare --name joint --runs spatial-train superglue-train`.
- For a later full audit, select the candidate list first, then use a new benchmark name with `--split all --limit 3928`. Keep the test split out of method selection. The benchmark commands never replace the baseline manifest.

## Separate confirmation cohort

The coarse multiscale method was developed after inspecting the 64-scene validation sweep. To check it on fresh scenes, run `uv run python scripts/confirmation.py`. The predefined primary comparison is `fixed/area/coarse_multiscale/none` versus `fixed/area/affine/none` on four-band area MAE and spectral angle. A secondary comparison uses the fixed blur. Both retain identical visits, baseline geometry, scoring support and encoding. The script selects the next 128 validation footprints in the same deterministic order, skipping intersections with training, the first 64 validation scenes and every previously accepted confirmation footprint. It rotates all five folds, averages measurements per scene and reports paired tile intervals in `comparisons/fresh/`. Nearby disjoint footprints can still be statistically related.
