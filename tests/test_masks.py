import numpy as np
import pytest

from worldstrat_realigned.masks import CLOUD, INVALID, SHADOW, build_mask, prepare_model


def test_scl_and_archive_masks_are_combined():
    lr = np.ones((12, 2, 3), dtype=np.float32)
    layers = {
        "dataMask": np.array([[1, 1, 0], [1, 1, 1]], dtype=np.float32),
        "CLM": np.zeros((2, 3), dtype=np.float32),
        "CLP": np.zeros((2, 3), dtype=np.float32),
        "SCL": np.array([[4, 8, 4], [3, 11, 0]], dtype=np.float32),
    }
    qa, metrics = build_mask(lr, layers)
    assert qa[0, 1] & CLOUD
    assert qa[1, 0] & SHADOW
    assert qa[0, 2] & INVALID
    # Snow/ice is a valid surface class for this optical benchmark and is
    # retained in the QA mask for downstream quality policies.
    assert not (qa[1, 1] & INVALID)
    assert qa[1, 2] & INVALID
    assert metrics["mask_source"] == "SCL+archive_masks"
    assert metrics["cloud_fraction"] == pytest.approx(1 / 6)
    assert metrics["snow_fraction"] == pytest.approx(1 / 6)


def test_clp_uses_explicit_uint8_probability_scale():
    lr = np.ones((12, 1, 4), dtype=np.float32)
    base = {"dataMask": np.ones((1, 4)), "CLM": np.zeros((1, 4))}
    qa, _ = build_mask(lr, {**base, "CLP": np.array([[0, 128, 0, 1]])})
    assert bool(qa[0, 1] & CLOUD)
    qa, _ = build_mask(lr, {**base, "CLP": np.array([[0, 100, 0, 255]])})
    assert not bool(qa[0, 1] & CLOUD)
    assert bool(qa[0, 3] & CLOUD)


def test_invalid_nonfinite_values_and_shape():
    lr = np.ones((12, 2, 2), dtype=np.float32)
    lr[:, 0, 0] = np.nan
    qa, metrics = build_mask(lr, {"dataMask": np.ones((2, 2))})
    assert qa[0, 0] & INVALID
    assert metrics["invalid_fraction"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        build_mask(np.ones((4, 2, 2)), {})


def test_missing_layers_are_conservative_and_json_safe():
    qa, metrics = build_mask(np.ones((12, 3, 2), dtype=np.float32), {})
    assert np.all(qa & INVALID)
    assert all(not isinstance(v, np.generic) for v in metrics.values())


def test_prepare_model_errors_and_hash(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_model(tmp_path / "missing.pt")
    p = tmp_path / "model.pt"
    p.write_bytes(b"abc")
    assert prepare_model(p)
    with pytest.raises(ValueError):
        prepare_model(p, sha256="00" * 32)
