import hashlib
import json
import shutil
import sys
import types
import zipfile

import numpy as np
import rasterio

from worldstrat_realigned import source
from worldstrat_realigned.validate import _replay_errors


def _sha(path):
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _write(path, count, shape, dtype, value=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="COG",
        height=shape[0],
        width=shape[1],
        count=count,
        dtype=dtype,
        crs="EPSG:32631",
        transform=rasterio.transform.from_origin(0, 320, 10, 10),
        blocksize=128,
        compress="deflate",
    ) as dst:
        dst.write(np.full((count, *shape), value, dtype=dtype))


def test_projected_replay_uses_original_reconstruction(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    release = tmp_path / "release"
    _write(release / "lr.tif", 12, (32, 32), "float32")
    _write(release / "hr.tif", 4, (96, 96), "uint16", 10000)
    _write(release / "qa.tif", 1, (32, 32), "uint8")
    lr_archive = source.cache_path(cache, "a", source.LR)
    lr_archive.parent.mkdir(parents=True)
    name = "lr_dataset/a/L2A/a-1-L2A_data.tiff"
    with zipfile.ZipFile(lr_archive, "w") as archive:
        archive.write(release / "lr.tif", name)
    spot = source.cache_path(cache, "a", source.HR)
    spot.parent.mkdir(parents=True)
    shutil.copyfile(release / "hr.tif", spot)

    calls = []

    def fake_project(encoded, valid, lr_rgbn, qa, *, method):
        calls.append((encoded.copy(), valid.copy(), lr_rgbn.shape, qa.shape, method))
        return encoded, {"projection_steps": 7}

    monkeypatch.setitem(
        sys.modules,
        "worldstrat_realigned.projection",
        types.SimpleNamespace(project_encoded=fake_project),
    )
    mapping = {"source_scale": 10000, "coefficients": [[1, 0]] * 4}
    row = {
        "id": "a",
        "n": 1,
        "source_lr": name,
        "source_lr_sha256": _sha(release / "lr.tif"),
        "lr": "lr.tif",
        "hr": "hr.tif",
        "qa": "qa.tif",
        "hr_scale": 10000,
        "source_hr": "hr_dataset/a/a_ps.tiff",
        "source_hr_sha256": _sha(spot),
        "version": "1.0.2",
        "warp_matrix": [1, 0, 0, 0, 1, 0],
        "radiometry_json": json.dumps(mapping),
        "projection_method": "smooth_backprojection",
        "projection_steps": 7,
    }
    assert _replay_errors(release, row, cache) == []
    assert len(calls) == 1
    assert calls[0][2:] == ((4, 32, 32), (32, 32), "smooth_backprojection")

    row["projection_steps"] = 3
    assert _replay_errors(release, row, cache) == ["projection_steps_mismatch"]
