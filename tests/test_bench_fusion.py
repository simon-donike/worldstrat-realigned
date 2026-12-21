from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

from worldstrat_sisr.bench_fusion import METHODS, fuse
from worldstrat_sisr.source import native_path


def _cache(root: Path, tile: str = "synthetic") -> None:
    for name in ("rgbn", "pan"):
        (root / "cache" / name).mkdir(parents=True)
    rgbn = np.array(
        [
            [[100, 200], [300, 400]],
            [[50, 100], [150, 200]],
            [[25, 50], [75, 100]],
            [[500, 600], [700, 800]],
        ],
        dtype=np.uint16,
    )
    pan = np.array(
        [
            [
                [100, 200, 300, 400],
                [200, 400, 600, 800],
                [300, 600, 900, 1200],
                [400, 800, 1200, 1600],
            ]
        ],
        dtype=np.uint16,
    )
    for name, array in (("rgbn", rgbn), ("pan", pan)):
        with rasterio.open(
            native_path(root / "cache", tile, name),
            "w",
            driver="GTiff",
            height=array.shape[1],
            width=array.shape[2],
            count=array.shape[0],
            dtype="uint16",
            transform=Affine.identity(),
        ) as dst:
            dst.write(array)


def test_all_methods_shape_scale_and_determinism(tmp_path: Path):
    _cache(tmp_path)
    for method in METHODS:
        first = fuse(tmp_path, "synthetic", method, (8, 8))
        second = fuse(tmp_path, "synthetic", method, (8, 8))
        assert first.shape == (4, 8, 8)
        assert first.dtype == np.float32
        assert np.isfinite(first).all()
        np.testing.assert_array_equal(first, second)
        assert first.max() > 0
        assert first.max() < 10000


def test_invalid_pixels_are_zero(tmp_path: Path):
    _cache(tmp_path)
    with rasterio.open(
        native_path(tmp_path / "cache", "synthetic", "rgbn"), "r+"
    ) as dst:
        band = dst.read(1)
        band[0, 0] = 0
        dst.write(band, 1)
    output = fuse(tmp_path, "synthetic", "native_upsampled", (8, 8))
    assert np.all(output[:, :4, :4] == 0)


def test_unknown_method_rejected(tmp_path: Path):
    _cache(tmp_path)
    try:
        fuse(tmp_path, "synthetic", "nope", (4, 4))
    except ValueError as exc:
        assert "unknown method" in str(exc)
    else:
        raise AssertionError("unknown method was accepted")
