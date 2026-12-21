import json

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from worldstrat_sisr.webassets import generate
from worldstrat_sisr.source import HR, cache_path


def _write(path, data, dtype="float32"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=dtype,
        crs="EPSG:4326",
        transform=from_origin(0, 1, 0.01, 0.01),
    ) as dst:
        dst.write(data.astype(dtype))


def test_generate_webp_and_json(tmp_path):
    root, release = tmp_path, tmp_path / "release"
    rng = np.random.default_rng(4)
    hr = rng.random((4, 24, 25), dtype=np.float32)
    lr = rng.random((12, 4, 5), dtype=np.float32)
    qa = np.zeros((1, 4, 5), dtype=np.uint8)
    _write(cache_path(root / "cache", "one", HR), hr * 9000, "uint16")
    _write(release / "hr.tif", hr * 10000, "uint16")
    _write(release / "lr.tif", lr)
    _write(release / "qa.tif", qa, "uint8")
    pd.DataFrame(
        [
            {
                "id": "one",
                "hr": "hr.tif",
                "lr": "lr.tif",
                "qa": "qa.tif",
                "warp_matrix": [1, 0, 0, 0, 1, 0],
                "source": "Landcover",
                "IPCC Class": "Forest",
                "lat": 1.0,
                "lon": 2.0,
                "highres_date": "2020-01-01",
                "lowres_date": "2020-01-02",
                "quality_pass": True,
            }
        ]
    ).to_parquet(release / "metadata.parquet")
    data = generate(root, tmp_path / "site", scene_ids=["one"], size=96)
    assert data["count"] == 1
    assert (tmp_path / "site" / "data.js").exists()
    assert len(list((tmp_path / "site" / "images").glob("00-*.webp"))) == 6
    assert (
        json.loads(
            (tmp_path / "site" / "data.js").read_text().split("= ", 1)[1].rstrip(";\n")
        )["scenes"][0]["id"]
        == "one"
    )


def test_benchmark_panel_uses_identical_finite_scenes():
    from worldstrat_sisr.webassets import _panel

    rows = pd.DataFrame(
        [
            dict(tile="a", variant="first", sam_deg=1.5, mae=0.1),
            dict(tile="a", variant="second", sam_deg=1.0, mae=0.2),
            dict(tile="b", variant="first", sam_deg=999, mae=0.3),
            dict(tile="b", variant="second", sam_deg=np.nan, mae=0.5),
        ]
    )
    stats = _panel(rows, {"first": "A", "second": "B"}, "sam_deg")
    assert stats == {"n": 1, "rows": [["A", 1.5, 0.1], ["B", 1.0, 0.2]]}
