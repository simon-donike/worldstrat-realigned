"""Render matched natural and false-color crops of the actual release pairs."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import rasterio

from worldstrat_realigned.cli import DEFAULT_ROOT

OUT = Path(__file__).resolve().parents[2] / "docs/handbook/assets"
SCENES = ("776198", "776629", "766638", "750496")


def render(release: Path) -> None:
    OUT.mkdir(exist_ok=True, parents=True)
    for scene in SCENES:
        (row,) = pq.read_table(
            release / "metadata.parquet", filters=[("id", "=", "Landcover-" + scene)]
        ).to_pylist()
        crops = []
        for field, bands in (("lr", (4, 3, 2, 8)), ("hr", (1, 2, 3, 4))):
            with rasterio.open(release / row[field]) as src:
                # The two grids share bounds. Read the central 80% of each axis.
                window = rasterio.windows.Window(
                    src.width * 0.1, src.height * 0.1, src.width * 0.8, src.height * 0.8
                )
                crop = src.read(bands, window=window, out_dtype="float32")
                if field == "hr":
                    crop /= 10000
                crops.append(crop.transpose(1, 2, 0))
        for mode, channels in (("rgb", [0, 1, 2]), ("nir", [3, 0, 1])):
            images = [crop[:, :, channels] for crop in crops]
            samples = np.concatenate(
                [a[np.all(np.isfinite(a) & (a > 0), axis=-1)] for a in images]
            )
            lo, hi = np.percentile(samples, [0.5, 99.5])
            for sensor, a in zip(("lr", "hr"), images):
                stretch = np.clip(np.nan_to_num((a - lo) / (hi - lo)), 0, 1) ** 0.78
                image = Image.fromarray(np.round(stretch * 255).astype("uint8"))
                image.save(
                    OUT / f"overview-{scene}-{mode}-{sensor}.webp",
                    quality=91,
                    lossless=sensor == "lr",
                )
        print(scene, row["lowres_date"], row["highres_date"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=DEFAULT_ROOT / "release")
    render(parser.parse_args().release)
