from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from worldstrat_realigned.report import generate


def _write(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=str(data.dtype),
        transform=from_origin(0, 1, 1, 1),
        crs="EPSG:4326",
    ) as dst:
        dst.write(data)


def test_generate_offline_report(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    _write(release / "lr/a.tif", np.ones((12, 4, 5), np.float32) * 0.2)
    _write(release / "hr/a.tif", np.ones((4, 8, 10), np.uint16) * 2000)
    _write(release / "qa/a.tif", np.zeros((1, 4, 5), np.uint8))
    pairs = pd.DataFrame(
        [
            {
                "id": "a",
                "split": "train",
                "quality_pass": True,
                "quality_score": 0.85,
                "quality_category": "tight",
                "flags": [],
                "lr": "lr/a.tif",
                "hr": "hr/a.tif",
                "qa": "qa/a.tif",
                "lon": 10.0,
                "lat": 20.0,
                "sam_deg": 0.5,
                "residual_median_lr": 0.1,
                "clear_fraction": 0.9,
            }
        ]
    )
    pairs.to_parquet(release / "metadata.parquet", index=False)
    pairs.assign(sam_before_deg=3.625).to_parquet(
        release / "metadata_full.parquet", index=False
    )
    result = generate(tmp_path)
    assert result == tmp_path / "reports/index.html"
    assert result.exists()
    assert "WorldStrat Realigned" in result.read_text()
    assert "3.625" in result.read_text()
    assert (tmp_path / "reports/coverage.png").exists()
    assert (tmp_path / "reports/quality_metrics.png").exists()
    assert "quality-flags.svg" in result.read_text()
    assert "quality-retention.csv" in result.read_text()
    assert "quality-retention.svg" in result.read_text()


def test_generate_handles_empty_manifest(tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    pd.DataFrame(
        columns=["id", "split", "quality_pass", "lr", "hr", "qa", "lon", "lat"]
    ).to_parquet(release / "metadata.parquet", index=False)
    result = generate(tmp_path, max_examples=0)
    assert result.exists()


def test_flag_chart_counts_pairs_once_per_flag(tmp_path):
    from xml.etree import ElementTree

    from worldstrat_realigned.report import _plot_flags

    rows = pd.DataFrame(
        {
            "flags": [
                ["local_shift", "spectral_angle", "local_shift"],
                ["local_shift"],
                [],
            ],
            "quality_pass": [False, False, True],
        }
    )
    svg = ElementTree.parse(tmp_path / _plot_flags(rows, tmp_path))
    labels = [node.text for node in svg.findall("{*}text")]
    assert labels[-9:] == [
        "Local shift",
        "2",
        "66.7%",
        "Spectral angle",
        "1",
        "33.3%",
        "Passed all checks",
        "1",
        "33.3%",
    ]
