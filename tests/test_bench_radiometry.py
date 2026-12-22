import json

import numpy as np
import pytest

from worldstrat_realigned.bench_radiometry import METHODS, apply, fit


def data(seed=2, h=48, w=51):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.01, 0.9, (4, h, w)).astype("float32")
    y = (
        x * np.array([0.8, 1.15, 0.95, 1.3], dtype="float32")[:, None, None]
        + np.array([0.03, -0.02, 0.01, 0.0], dtype="float32")[:, None, None]
    )
    return x, y.astype("float32")


@pytest.mark.parametrize("method", METHODS)
def test_all_methods_are_json_safe_and_replayable(method):
    x, y = data()
    mask = np.ones(x.shape[1:], bool)
    mapping = fit(x, y, mask, method)
    json.dumps(mapping, allow_nan=False)
    out = apply(x, mapping)
    assert out.shape == x.shape
    assert np.isfinite(out).all()


@pytest.mark.parametrize("method", METHODS)
def test_fit_mask_is_strictly_respected(method):
    x, y = data()
    mask = np.zeros(x.shape[1:], bool)
    mask[:24] = True
    altered = y.copy()
    altered[:, ~mask] += 100
    first = fit(x, y, mask, method)
    second = fit(x, altered, mask, method)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_held_out_affine_and_histogram_recover_known_mapping():
    x, y = data(seed=4)
    mask = np.indices(x.shape[1:])[0] < 30
    held = ~mask
    for method in ("affine", "histogram", "crossband"):
        mapping = fit(x, y, mask, method)
        pred = apply(x, mapping)
        assert np.mean(np.abs(pred[:, held] - y[:, held])) < 0.035, method


def test_local_correction_is_low_frequency_and_preserves_fine_shape():
    x, y = data(seed=8, h=64, w=66)
    yy, xx = np.indices(x.shape[1:])
    y = y + (0.03 * np.sin(xx / 14) + 0.02 * np.cos(yy / 17)).astype("float32")
    mapping = fit(x, y, np.ones(x.shape[1:], bool), "local_affine")
    out = apply(x, mapping)
    assert out.shape == x.shape
    assert np.mean(np.abs(out - y)) < np.mean(np.abs(x - y))
    assert np.abs(np.diff(out[0], axis=1)).mean() > 0


def test_invalid_inputs_fail_loudly():
    x, y = data(h=8, w=9)
    with pytest.raises(ValueError):
        fit(x, y, np.ones((8, 8), bool), "affine")
    with pytest.raises(ValueError):
        fit(x, y, np.ones((8, 9), bool), "made_up")
    with pytest.raises(ValueError):
        apply(np.zeros((3, 8, 9), dtype="float32"), {"method": "identity"})
