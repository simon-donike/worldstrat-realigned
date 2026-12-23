# WorldStrat Realigned

[![DOI 10.5281/zenodo.25525586](https://zenodo.org/badge/DOI/10.5281/zenodo.25525586.svg)](https://doi.org/10.5281/zenodo.25525586)

WorldStrat Realigned is an independent derivative of [WorldStrat v1.1](https://worldstrat.github.io/).

Version **1.1.0** pairs 3,903 Sentinel-2 observations (10 m, 12 bands) with SPOT targets (1.5 m, RGB and near-infrared) for single-image super-resolution. We register and color-match SPOT before export. The loader reads the stored rasters and crops or resizes them on request. Paired imagery is for [non-commercial use](NOTICE.md).

The scenes cover about 9,628 km² worldwide, counting overlapping areas once. The nominal resolution ratio is 6.67×.

[Hugging Face](https://huggingface.co/datasets/simon-donike/worldstrat-realigned) · [Zenodo (31.1 GB)](https://doi.org/10.5281/zenodo.25525586) · [Explore the imagery](https://worldstrat-realigned.opensr.eu/) · [Handbook](https://worldstrat-realigned.opensr.eu/handbook/) · [Build guide](https://worldstrat-realigned.opensr.eu/handbook/guide.html)

[![Sentinel-2 and aligned SPOT on either side of the same road, captured one day apart.](docs/handbook/figures/pair.webp)](https://worldstrat-realigned.opensr.eu/?scene=Landcover-730059#compare)

## Open in Colab

Choose **Runtime → Run all** in a CPU runtime. The notebooks install the loader and download only the files they use.

| Notebook | What you’ll see | Run online |
| --- | --- | --- |
| [Load matching crops](notebooks/01_load_worldstrat_realigned.ipynb) | Compare cutoffs, inspect a pair and build a 4× PyTorch batch. | [Open in Colab ↗](https://colab.research.google.com/github/simon-donike/worldstrat-realigned/blob/main/notebooks/01_load_worldstrat_realigned.ipynb) |
| [Explore data quality](notebooks/02_quality_and_landcover.ipynb) | Plot retention curves, select one band or a minimum score, and check a pair against all 16 visits. | [Open in Colab ↗](https://colab.research.google.com/github/simon-donike/worldstrat-realigned/blob/main/notebooks/02_quality_and_landcover.ipynb) |

## Try one scene

From a clone of this repository, use [uv](https://docs.astral.sh/uv/) with Python 3.12 or 3.13. The example downloads one scene and the cloud model, builds a pair and loads a 4× crop. For an existing release, skip the download and build steps and replace `demo/release` with the directory containing `metadata.parquet`.

```bash
uv sync --locked
uv run worldstrat-realigned download --root ./demo --limit 1
uv run worldstrat-realigned build --root ./demo --limit 1
uv run python - <<'PY'
from worldstrat_realigned.dataset import WorldStratRealigned

pairs = WorldStratRealigned("demo/release", crop_size_lr=128, crop_size_hr=512)
sample = pairs[0]
print(tuple(sample["lr"].shape), tuple(sample["hr"].shape))
# (12, 128, 128) (4, 512, 512)
PY
```

[Load training batches](https://worldstrat-realigned.opensr.eu/handbook/guide.html#load) · [Inspect masks and native pixels](https://worldstrat-realigned.opensr.eu/handbook/guide.html#native) · [Build a 64-scene pilot](https://worldstrat-realigned.opensr.eu/handbook/guide.html#pilot)

## Alignment and color

| Median across measured scenes | Before | After | Scenes |
| --- | ---: | ---: | ---: |
| Residual shift in Sentinel-2 pixels | 0.621 | **0.215** | 3,741 |
| Spectral angle on the registered image | 3.989° | **2.685°** | 3,903 |
| Four-band mean absolute error on the 10 m grid | 0.04236 | **0.01708** | 3,903 |

[Metric definitions](https://worldstrat-realigned.opensr.eu/handbook/metrics.html#definitions) · [Registration and calibration](https://worldstrat-realigned.opensr.eu/handbook/alignment.html)

## Select training pairs

`WorldStratRealigned` returns all scores by default. `make_dataloader` starts at 0.60. Each scene keeps one visit, even if all 16 candidates fall in the Review band.

| Minimum score | Pairs in this band | Pairs kept at or above minimum | Train kept | Pairs excluded |
| --- | ---: | ---: | ---: | ---: |
| Review · 0.00 | 2,133 | 3,903 | 3,109 | 0 |
| **Balanced · 0.60** | 832 | **1,770** | **1,421** | **2,133** |
| Tight · 0.80 | 938 | 938 | 761 | 2,965 |

For [evaluation](https://worldstrat-realigned.opensr.eu/handbook/guide.html#benchmark), use `benchmark=True` with `split="train"`, `"val"` or `"test"`. This applies the 0.60 cutoff and excludes flagged cross-split overlaps, leaving 1,407 train, 166 validation and 170 test pairs.

Filter by [quality](https://worldstrat-realigned.opensr.eu/handbook/metrics.html#score) or land cover in [`metadata.parquet`](https://worldstrat-realigned.opensr.eu/handbook/manifest.html#fields). `metadata_full.parquet` adds transforms, calibration coefficients and checksums. `revisits.parquet` covers all 62,448 visits.

## Run the notebooks locally

The notebooks fetch individual files from [Hugging Face](https://huggingface.co/datasets/simon-donike/worldstrat-realigned/tree/6e02a2a1fc618bc4c06e6bbc441b2614e6a50c54). For offline use, extract the index and all 27 image ZIPs from [Zenodo](https://doi.org/10.5281/zenodo.25525586) to one directory. Set `WORLDSTRAT_RELEASE` to that directory. See the [download and verification instructions](https://worldstrat-realigned.opensr.eu/handbook/guide.html#colab).

From the repository root, run

```bash
uv run --with jupyterlab --with huggingface_hub jupyter lab notebooks/
```

## Citation and data rights

> **Please cite both datasets and the original paper.**
>
> *WorldStrat Realigned* v1.1.0 by Simon Donike, University of Valencia ([OpenSR](https://opensr.eu/)). [Zenodo DOI 10.5281/zenodo.25525586](https://doi.org/10.5281/zenodo.25525586).
>
> Julien Cornebise, Ivan Oršolić and Freddie Kalaitzis. [*The WorldStrat Dataset* v1.1](https://doi.org/10.5281/zenodo.15382551) (2025) and [*Open High-Resolution Satellite Imagery: The WorldStrat Dataset – With Application to Super-Resolution*](https://doi.org/10.52202/068431-1884) (NeurIPS 2022).

[BibTeX](docs/worldstrat.bib) · [Citation metadata](CITATION.cff) · [Data rights and disclaimer](NOTICE.md)

SPOT imagery © Airbus DS 2013–2021. Targets and previews are for **non-commercial use** under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Contains modified Copernicus Sentinel data 2017–2022, processed by Sentinel Hub, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Land-cover maps adapted from [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221) by Zanaga et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.
