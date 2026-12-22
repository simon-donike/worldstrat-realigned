# WorldStrat Realigned

**An aligned adaptation of [WorldStrat](https://worldstrat.github.io/) for single-image super-resolution.** Train on a real 10 m Sentinel-2 observation paired with a 1.5 m SPOT target.

Version **1.1.0** includes 3,928 pairs. Each has a quality score, a validity mask and an ESA WorldCover map. Paired imagery is for [non-commercial use](NOTICE.md). The Hugging Face and Zenodo uploads are in progress.

**[Explore the imagery →](https://simon-donike.github.io/worldstrat-realigned/)** · **[Technical handbook →](https://simon-donike.github.io/worldstrat-realigned/handbook/)** · [Build the dataset](https://simon-donike.github.io/worldstrat-realigned/handbook/guide.html)

<a href="https://simon-donike.github.io/worldstrat-realigned/?scene=Landcover-730059#compare">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/handbook/figures/pair.webp">
    <img src="docs/handbook/figures/reveal.gif" width="100%" alt="A road runs continuously across the divider between Sentinel-2 and aligned SPOT. Field boundaries sharpen on the SPOT side.">
  </picture>
</a>

*Follow the road across the divider. These images of Landcover-730059 were taken a day apart. [Compare them on the same 10 m grid.](https://simon-donike.github.io/worldstrat-realigned/?scene=Landcover-730059#compare)*

## Try one scene

From a clone of this repository, use [uv](https://docs.astral.sh/uv/) with Python 3.12 or 3.13. These commands fetch the source files and cloud model for a one-scene build, then load a matching 4× crop. If you already have the dataset, skip the two `worldstrat-realigned` commands and point `WorldStratRealigned` at the directory containing `metadata.parquet`.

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

[Load training batches](https://simon-donike.github.io/worldstrat-realigned/handbook/guide.html#load) · [Inspect masks and native pixels](https://simon-donike.github.io/worldstrat-realigned/handbook/guide.html#native) · [Build a 64-scene pilot](https://simon-donike.github.io/worldstrat-realigned/handbook/guide.html#pilot)

## Unaligned vs. aligned

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/handbook/figures/alignment.webp">
  <img src="docs/handbook/figures/alignment.gif" width="100%" alt="Both panels alternate with the same Sentinel-2 reference. The dark field jumps past the fixed marks on the unaligned side and stays close to them on the aligned side.">
</picture>

Watch the dark field at the white marks. Both panels switch to **the same Sentinel-2 reference**, then show SPOT averaged to 10 m and at full detail. On Landcover-936484, the median shift fell from **1.224 to 0.136 Sentinel-2 pixels**. The crop and color stretch stay fixed.

| Median across the baseline | Before | After | Scenes |
| --- | ---: | ---: | ---: |
| Residual shift in Sentinel-2 pixels | 0.621 | **0.215** | 3,766 |
| Spectral angle on the registered image | 3.984° | **2.675°** | 3,928 |
| Four-band mean absolute error on the 10 m grid | 0.04233 | **0.01706** | 3,928 |

[How we measure the match](https://simon-donike.github.io/worldstrat-realigned/handbook/metrics.html#definitions) · [See the registration step by step](https://simon-donike.github.io/worldstrat-realigned/handbook/alignment.html) · [Compare methods](https://simon-donike.github.io/worldstrat-realigned/handbook/benchmarks.html)

## Pick your training set before opening a raster

The release keeps **all 3,928 pairs** and compares **62,848 visits**. Every pair has one reproducible `quality_score` from 0 to 1. `WorldStratRealigned` returns all scores by default. The `make_dataloader` helper applies a **0.60** cutoff. The [34-field manifest](https://simon-donike.github.io/worldstrat-realigned/handbook/manifest.html#fields) in `metadata.parquet` gives you the file paths, split, dates, location, land cover and quality measures for each pair.

For each scene we select the nearest Tight visit in time, then the nearest Balanced visit if none is Tight. Both require reliable registration and radiometry, ≥90% clear overlap, a gap of at most 14 days and a 90th-percentile residual ≤0.5 Sentinel-2 pixels. Otherwise the best available Review visit stays in the dataset.

| Minimum score | Pairs in this band | Pairs kept at or above minimum | Train kept | Pairs excluded |
| --- | ---: | ---: | ---: | ---: |
| Review · 0.00 | 2,133 | 3,928 | 3,109 | 0 |
| **Balanced · 0.60** | 843 | **1,795** | **1,421** | **2,133** |
| Tight · 0.80 | 952 | 952 | 761 | 2,976 |

The band sets minimum standards for both spatial and spectral agreement. Within each band, geometry and four-band spectral agreement each carry 40% of the weight. Timing and post-registration correlation each carry 10%. Clear overlap scales the result within that band. [Explore the score and retention by split](https://simon-donike.github.io/worldstrat-realigned/handbook/metrics.html#score).

For the [recommended evaluation subset](https://simon-donike.github.io/worldstrat-realigned/handbook/guide.html#benchmark), use `benchmark=True` with a known split and no other score selector. This applies the 0.60 cutoff and excludes footprints flagged for overlap across splits. It keeps 1,407 training, 166 validation and 170 test pairs.

For processing details, open `metadata_full.parquet`. It keeps all 128 baseline fields for the same pairs, including transforms, calibration coefficients and checksums. Use `revisits.parquet` to compare all 16 candidates for a scene.

## Run the notebooks locally or in Colab

Set `LOCAL_RELEASE` in the setup cell or point `WORLDSTRAT_RELEASE` at the directory containing `metadata.parquet`. In Colab, mount that directory first. See the [notebook guide](https://simon-donike.github.io/worldstrat-realigned/handbook/guide.html#colab) for setup instructions.

| Notebook | What you’ll see | Preview |
| --- | --- | --- |
| [Load matching crops](notebooks/01_load_worldstrat_realigned.ipynb) | Compare cutoffs, inspect a pair and build a 4× PyTorch batch. | [Open in Colab ↗](https://colab.research.google.com/github/simon-donike/worldstrat-realigned/blob/main/notebooks/01_load_worldstrat_realigned.ipynb) |
| [Explore data quality](notebooks/02_quality_and_landcover.ipynb) | Plot retention curves, select one band or a minimum score, and check a pair against all 16 visits. | [Open in Colab ↗](https://colab.research.google.com/github/simon-donike/worldstrat-realigned/blob/main/notebooks/02_quality_and_landcover.ipynb) |

## Cite WorldStrat Realigned

Simon Donike, Universitat de València, [OpenSR](https://opensr.eu/). *WorldStrat Realigned*, v1.1.0. Reserved Zenodo DOI `10.5281/zenodo.25525586`.

[BibTeX](docs/worldstrat.bib) · [Citation metadata](CITATION.cff) · [Data rights and disclaimer](NOTICE.md)

Julien Cornebise, Ivan Oršolić and Freddie Kalaitzis created [WorldStrat](https://doi.org/10.5281/zenodo.15382551). This project independently adapts v1.1 for SISR. Please also cite their [NeurIPS paper](https://doi.org/10.52202/068431-1884) and original dataset.

SPOT imagery © Airbus DS 2013–2021. Targets and previews are for **non-commercial use** under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Contains modified Copernicus Sentinel data 2017–2022, processed by Sentinel Hub, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Land-cover maps adapted from [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221) by Zanaga et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.
