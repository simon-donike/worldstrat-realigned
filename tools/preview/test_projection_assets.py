import numpy as np
import pandas as pd
import rasterio
import pytest
from rasterio.transform import from_origin

from worldstrat_realigned.source import HR, cache_path
from webassets import generate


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


def _manifest(root, hr_name, lr_name, qa_name, **extra):
    pd.DataFrame(
        [
            {
                "id": "one",
                "hr": hr_name,
                "lr": lr_name,
                "qa": qa_name,
                "warp_matrix": [1, 0, 0, 0, 1, 0],
                "source": "Landcover",
                "IPCC Class": "Forest",
                "quality_pass": True,
                **extra,
            }
        ]
    ).to_parquet(root / "release" / "metadata.parquet")


def test_projection_preview_and_aggregate(tmp_path):
    base, proj = tmp_path / "base", tmp_path / "projection"
    rng = np.random.default_rng(4)
    hr = rng.random((4, 24, 25), dtype=np.float32)
    projected = np.clip(hr * 0.95, 0, 1)
    lr = rng.random((12, 4, 5), dtype=np.float32)
    qa = np.zeros((1, 4, 5), dtype=np.uint8)
    _write(cache_path(base / "cache", "one", HR), hr * 9000, "uint16")
    _write(base / "release" / "hr.tif", hr * 10000, "uint16")
    _write(base / "release" / "lr.tif", lr)
    _write(base / "release" / "qa.tif", qa, "uint8")
    _manifest(base, "hr.tif", "lr.tif", "qa.tif", hr_sha256="baseline-digest")
    _write(proj / "release" / "hr.tif", projected * 10000, "uint16")
    _write(proj / "release" / "lr.tif", lr)
    _write(proj / "release" / "qa.tif", qa, "uint8")
    _manifest(
        proj,
        "hr.tif",
        "lr.tif",
        "qa.tif",
        baseline_hr_sha256="baseline-digest",
        projection_mae_before=0.2,
        projection_mae_after=0.1,
        projection_sam_before=4.0,
        projection_sam_after=2.0,
        projection_detail_cosine=0.91,
        projection_pixels=20,
    )
    data = generate(
        base, tmp_path / "site", scene_ids=["one"], size=64, projection_root=proj
    )
    assert data["projection"]["count"] == 1
    assert data["projection"]["improved"] == 1
    assert data["scenes"][0]["projectionBefore"] == 0.2
    assert (tmp_path / "site" / "images" / "00-projected.webp").exists()
    assert (tmp_path / "site" / "images" / "00-projected-nir.webp").exists()


def test_projection_rejects_stale_baseline_digest(tmp_path):
    base, proj = tmp_path / "base", tmp_path / "projection"
    rng = np.random.default_rng(2)
    hr = rng.random((4, 8, 8), dtype=np.float32)
    lr = rng.random((12, 2, 2), dtype=np.float32)
    qa = np.zeros((1, 2, 2), dtype=np.uint8)
    _write(cache_path(base / "cache", "one", HR), hr * 10000, "uint16")
    for root in (base, proj):
        _write(root / "release" / "hr.tif", hr * 10000, "uint16")
        _write(root / "release" / "lr.tif", lr)
        _write(root / "release" / "qa.tif", qa, "uint8")
    _manifest(base, "hr.tif", "lr.tif", "qa.tif", hr_sha256="good")
    _manifest(proj, "hr.tif", "lr.tif", "qa.tif", baseline_hr_sha256="stale")
    with pytest.raises(ValueError, match="different baseline HR digest"):
        generate(base, tmp_path / "site", scene_ids=["one"], projection_root=proj)


def test_outline_uses_pixel_edges_and_forward_direction():
    from webassets import _footprint

    transform = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, -0.5]])
    footprint = _footprint(transform, None, (50, 100))
    assert footprint["dx"] == 1 and footprint["dy"] == -0.5
    np.testing.assert_allclose(
        footprint["outline"], [[0.01, -0.01], [1.01, -0.01], [1.01, 0.99], [0.01, 0.99]]
    )
    # The correction grid records inverse displacements at output points.
    field = np.zeros((9, 9, 2))
    field[..., 0] = 0.25
    field[4, 4, 1] = -0.2
    footprint = _footprint(transform, field.ravel().tolist(), (50, 100))
    assert footprint["dx"] == 0.75 and footprint["dy"] == pytest.approx(-0.3)
    np.testing.assert_allclose(footprint["outline"][0], [0.0075, -0.01])
    assert len(footprint["outline"]) == 144
