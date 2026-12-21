from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from worldstrat_sisr.dataset import WorldStratSISR, read_pair


def _write(path: Path, data: np.ndarray) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[-1],
        height=data.shape[-2],
        count=data.shape[0],
        dtype=str(data.dtype),
        transform=from_origin(0, 0, 1, 1),
    ) as dst:
        dst.write(data)


def test_full_pair_and_noninteger_crop(tmp_path):
    lr = np.arange(12 * 5 * 7, dtype=np.float32).reshape(12, 5, 7) / 10000
    hr = np.full((4, 17, 23), 10000, dtype=np.uint16)
    qa = np.zeros((1, 5, 7), dtype=np.uint8)
    _write(tmp_path / "lr.tif", lr)
    _write(tmp_path / "hr.tif", hr)
    _write(tmp_path / "qa.tif", qa)
    pd.DataFrame(
        [
            {
                "id": "x",
                "lr": "lr.tif",
                "hr": "hr.tif",
                "qa": "qa.tif",
                "split": "train",
                "quality_pass": True,
            }
        ]
    ).to_parquet(tmp_path / "metadata.parquet")
    whole = read_pair(
        tmp_path, {"id": "x", "lr": "lr.tif", "hr": "hr.tif", "qa": "qa.tif"}
    )
    assert whole["lr"].shape == (12, 5, 7)
    assert whole["hr"].shape == (4, 17, 23)
    assert np.allclose(whole["hr"], 1)
    crop = WorldStratSISR(tmp_path, crop_size_lr=(2, 3))[0]
    assert crop["lr"].shape == (12, 2, 3)
    assert crop["hr"].shape[1:] in ((7, 10), (6, 10), (7, 11), (6, 11))


def test_quality_and_split_filter(tmp_path):
    pd.DataFrame(
        [
            {
                "id": "x",
                "lr": "a",
                "hr": "b",
                "qa": "c",
                "split": "train",
                "quality_pass": True,
            },
            {
                "id": "y",
                "lr": "a",
                "hr": "b",
                "qa": "c",
                "split": "test",
                "quality_pass": False,
            },
        ]
    ).to_parquet(tmp_path / "metadata.parquet")
    assert len(WorldStratSISR(tmp_path, split="train", quality_only=True)) == 1
