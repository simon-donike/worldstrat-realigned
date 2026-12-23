# WorldStrat Realigned · Data rights and attribution

Simon Donike developed WorldStrat Realigned at the University of Valencia within the [OpenSR project](https://opensr.eu/). It is an independent adaptation of [WorldStrat v1.1](https://doi.org/10.5281/zenodo.15382551) by Julien Cornebise, Ivan Oršolić and Freddie Kalaitzis. The original team and data providers have not endorsed this adaptation. Please credit the [paper](https://doi.org/10.52202/068431-1884) and the original dataset alongside this derivative.

**Use the paired imagery for non-commercial purposes only.** The [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en) restriction follows the SPOT content into the aligned targets, previews and other adaptations that incorporate it. A new DOI does not change the upstream licenses.

WorldStrat Realigned © Simon Donike to the extent he holds rights in the original dataset contributions. The paired product is offered under CC BY-NC 4.0 to the extent those rights are held by the contributor. Third-party material remains subject to its own terms. No ownership of the source imagery, labels or maps is claimed.

| Component | Origin and changes | Conditions |
| --- | --- | --- |
| SPOT 6/7 targets and imagery in comparisons | Includes material © Airbus DS 2013–2021. We registered and resampled the pansharpened imagery, calibrated four bands and encoded the output. Previews may include crops, display stretches, outlines or animations. | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| Sentinel-2 observations and original WorldStrat labels | Contains modified Copernicus Sentinel data 2017–2022, processed by Sentinel Hub. We selected one observation per tile, preserved the supplied input samples, repackaged the rasters and indexed the visits and splits. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Land-cover rasters, maps and proportions | Adapted from Zanaga et al. (2022), [ESA WorldCover 10 m 2021 v200](https://doi.org/10.5281/zenodo.7254221). We sampled class codes on the Sentinel-2 grid and summarized mapped areas. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.

WorldStrat’s LCCS and IPCC classes come from [ESA CCI Land Cover](https://cds.climate.copernicus.eu/licences/satellite-land-cover). Its settlement classes come from the [Global Human Settlement Layer (GHSL), GHS-SMOD R2019A](https://doi.org/10.2905/42E8BE89-54FF-464E-BE7B-BF9E64DA5218) produced by the European Commission’s Joint Research Centre (JRC). The [WorldStrat team](https://papers.nips.cc/paper_files/paper/2022/file/a6fe99561d9eb9c90b322afe664587fd-Supplemental-Datasets_and_Benchmarks.pdf#page=9) also used locations from UNHCR, Amnesty International and ASMSpotter to select scenes.

We derived QA masks, registration diagnostics, radiometric fits and ranking scores for these pairs. The package-level non-commercial notice covers use of the combined product. Independently licensed components retain the permissions above. See the [original license file](https://zenodo.org/records/15382551/files/LICENSE.txt), included unchanged in the data distribution, and the [upstream licensing statement](https://github.com/worldstrat/worldstrat#licences). The sources are provided without warranty.

When sharing the data or an adaptation, preserve attribution, copyright and license notices, source links, warranty disclaimers and indications of prior changes. Describe your changes and avoid implying endorsement. Do not add restrictions that prevent exercise of the upstream rights. Commercial use of SPOT-based material requires separate permission or another legal basis. The purpose of the use matters even if access is free. Applicable exceptions and limitations remain available.

## Disclaimer and responsible use

The dataset is provided as is, without warranties of accuracy, completeness or fitness for a particular purpose, to the extent permitted by law. See section 5 of [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en#s5) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en#s5) for the applicable disclaimers and limits of liability.

SPOT targets are estimates calibrated using the paired Sentinel-2 observation. Acquisition dates differ, scenes may have changed, and registration, cloud masks, class labels and quality scores can be wrong. Independently verify any conclusions that could affect people or property.

The imagery and metadata are georeferenced. Some sites concern vulnerable populations, as described in the [WorldStrat datasheet, pp. 16–18](https://papers.nips.cc/paper_files/paper/2022/file/a6fe99561d9eb9c90b322afe664587fd-Supplemental-Datasets_and_Benchmarks.pdf#page=16). A sampling label does not establish who is present at a site. Consider the risk of exposing sensitive locations before sharing maps, crops or linked records. The copyright licenses do not clear privacy or other third-party rights. This guidance adds no license conditions.

For concerns about data rights or safety, contact [the project author](https://isp.uv.es/pages/opensr/team.html). Please avoid posting sensitive coordinates in public issues.

## Processing dependencies

The build uses [CloudSEN12](https://doi.org/10.1038/s41597-022-01878-2) for cloud and shadow estimates when scene classification is unavailable. The [model weights](https://huggingface.co/isp-uv-es/cloudsen12_models) have separate [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms and are excluded from the dataset. The data distribution excludes model weights, source archives, processing caches and third-party software. These data notices grant no separate software license.
