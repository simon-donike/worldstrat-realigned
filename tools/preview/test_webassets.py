import json

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from webassets import generate
from worldstrat_realigned.source import HR, cache_path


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
    data = generate(
        root, tmp_path / "site", scene_ids=["one"], size=96, benchmarks=True
    )
    assert data["count"] == 1
    assert data["retention"] is None
    assert data["benchmarks"]["fresh"]["n"] == 128
    assert (tmp_path / "site" / "data.js").exists()
    images = tmp_path / "site" / "images"
    assert data["scenes"][0]["hasNir"]
    assert len(list(images.glob("00-*.webp"))) == 14
    assert (images / "00-matched.webp").read_bytes() != (
        images / "00-lr.webp"
    ).read_bytes()
    assert (
        json.loads(
            (tmp_path / "site" / "data.js").read_text().split("= ", 1)[1].rstrip(";\n")
        )["scenes"][0]["id"]
        == "one"
    )


def test_composites_use_real_nir_and_match_the_two_grids(tmp_path):
    root = tmp_path / "source"
    release = root / "release"
    # Blue dominates RGB. NIR dominates the false-color composite. All
    # unused Sentinel-2 bands, including B8A, have a different signature.
    rgbn = np.array([0.3, 0.1, 0.75, 0.9], dtype="float32")
    hr = np.broadcast_to(rgbn[:, None, None], (4, 32, 32))
    lr = np.zeros((12, 8, 8), dtype="float32")
    lr[[3, 2, 1, 7]] = rgbn[:, None, None]
    _write(cache_path(root / "cache", "one", HR), hr * 10000, "uint16")
    _write(release / "hr.tif", hr * 10000, "uint16")
    _write(release / "lr.tif", lr)
    record = dict(id="one", hr="hr.tif", lr="lr.tif", warp_matrix=[1, 0, 0, 0, 1, 0])
    pd.DataFrame([record]).to_parquet(release / "metadata.parquet")
    site = tmp_path / "site"
    generate(root, site, scene_ids=["one"], size=32)
    for view in ("lr", "matched", "initial", "registered", "before", "after", "thumb"):
        with Image.open(site / "images" / f"00-{view}.webp") as rgb:
            red, green, blue = rgb.getpixel((16, 16))
            assert blue > red > green
        with Image.open(site / "images" / f"00-{view}-nir.webp") as nir:
            red, green, blue = nir.getpixel((16, 16))
            assert red > green > blue

    # An RGB-only pilot cannot supply a matching second composite.
    _write(release / "lr.tif", lr[[3, 2, 1]])
    legacy = tmp_path / "rgb-only"
    data = generate(root, legacy, scene_ids=["one"], size=32)
    assert not data["scenes"][0]["hasNir"]
    assert not list((legacy / "images").glob("*-nir.webp"))


def test_generate_manifest_cover_preview_and_quality_fields(tmp_path):
    """The explorer serializes the categorical map and pair-level score."""
    root, release = tmp_path, tmp_path / "release"
    rng = np.random.default_rng(12)
    hr = rng.random((4, 24, 25), dtype=np.float32)
    lr = rng.random((12, 4, 5), dtype=np.float32)
    qa = np.zeros((1, 4, 5), dtype=np.uint8)
    cover = np.array(
        [
            [
                [40, 40, 10, 0, 20],
                [40, 10, 0, 0, 20],
                [10, 10, 0, 20, 20],
                [0, 0, 20, 20, 20],
            ]
        ],
        dtype=np.uint8,
    )
    _write(cache_path(root / "cache", "cover", HR), hr * 9000, "uint16")
    _write(release / "hr.tif", hr * 10000, "uint16")
    _write(release / "lr.tif", lr)
    _write(release / "qa.tif", qa, "uint8")
    _write(release / "worldcover.tif", cover, "uint8")
    pairs = pd.DataFrame(
        [
            {
                "id": "cover",
                "hr": "hr.tif",
                "lr": "lr.tif",
                "qa": "qa.tif",
                "worldcover": "worldcover.tif",
                "worldcover_percentages_json": '{"10":25.0,"20":30.0,"40":45.0}',
                "worldcover_valid_fraction": 1.0,
                "worldcover_majority_name": "Cropland",
                "quality_score": 0.8125,
                "quality_category": "tight",
                "selection_reason": "nearest_tight",
                "version": "1.1.0",
                "split": "train",
                "mae": 0.015,
                "residual_median_hr": 0.7,
                "residual_p90_lr": 0.4,
                "warp_matrix": [1, 0, 0, 0, 1, 0],
                "source": "Landcover",
                "IPCC Class": "Cropland",
                "lat": 1.0,
                "lon": 2.0,
                "highres_date": "2020-01-01",
                "lowres_date": "2020-01-02",
                "quality_pass": True,
            }
        ]
    )
    pairs.drop(columns="warp_matrix").to_parquet(release / "metadata.parquet")
    pairs.to_parquet(release / "metadata_full.parquet")

    data = generate(root, tmp_path / "site", scene_ids=["cover"], size=96)
    assert data["scenes"][0]["qualityScore"] == 0.8125
    assert data["scenes"][0]["selectionReason"] == "nearest_tight"
    assert data["scenes"][0]["proxyMae"] == 0.015
    assert data["scenes"][0]["medianShiftHR"] == 0.7
    assert data["scenes"][0]["localShiftLR"] == 0.4
    assert data["version"] == "1.1.0"
    assert data["qualityCategories"] == {"review": 0, "balanced": 0, "tight": 1}
    for split in ("train", "all"):
        assert data["retention"]["splits"][split][80:83] == [1, 1, 0]
    preview = data["scenes"][0]["cover"]
    assert preview["map"] is True
    assert preview["valid"] == 1.0
    assert [row[0] for row in preview["classes"]] == [40, 20, 10]
    assert preview["classes"][0][1:] == ["Cropland", 45.0, "#f6d673"]
    cover_png = tmp_path / "site" / "images" / "00-cover.png"
    assert cover_png.exists()
    assert cover_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_cover_preview_is_optional_when_map_is_missing(tmp_path):
    """Older manifests remain usable without WorldCover sidecars."""
    from webassets import _cover_preview

    row = {"id": "legacy", "worldcover_percentages_json": ""}
    assert _cover_preview(tmp_path, row, tmp_path / "cover.png") is None
