import json

import numpy as np
import pytest

from worldstrat_realigned.bench_color import METHODS, apply, fit


def sample(seed=4, h=42, w=47):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.02, 0.8, (4, h, w)).astype("float32")
    mix = np.array(
        [
            [0.9, 0.05, 0, 0.0],
            [0, 1.1, 0.03, 0],
            [0.02, 0, 0.95, 0.02],
            [0, 0, 0.04, 1.2],
        ],
        dtype="float32",
    )
    y = (
        np.einsum("ab,bhw->ahw", mix, x)
        + np.array([0.02, -0.01, 0.03, 0], dtype="float32")[:, None, None]
    )
    return x, y


@pytest.mark.parametrize("method", METHODS)
def test_methods_are_safe_and_json_replayable(method):
    x, y = sample()
    mapping = fit(x, y, np.ones(x.shape[1:], bool), method)
    json.dumps(mapping, allow_nan=False)
    out = apply(x, mapping)
    assert out.dtype == np.float32
    assert out.shape == x.shape
    assert np.isfinite(out).all()


@pytest.mark.parametrize("method", METHODS)
def test_mask_prevents_leakage(method):
    x, y = sample()
    mask = np.indices(x.shape[1:])[0] < 21
    altered = y.copy()
    altered[:, ~mask] += 20
    a = fit(x, y, mask, method)
    b = fit(x, altered, mask, method)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_multivariate_methods_reduce_held_out_error():
    x, y = sample(seed=9)
    rows = np.indices(x.shape[1:])[0] < 28
    held = ~rows
    for method in METHODS:
        pred = apply(x, fit(x, y, rows, method))
        # Covariance transport matches scene statistics rather than the
        # pointwise sensor response, so its held-out error is intentionally a
        # looser sanity bound than the affine candidates.
        assert np.mean(np.abs(pred[:, held] - y[:, held])) < (
            0.015 if method == "covariance_ot" else 0.003
        ), method


def test_bounds_prevent_quadratic_extrapolation_explosion():
    x, y = sample(seed=1)
    mapping = fit(x, y, np.ones(x.shape[1:], bool), "quadratic")
    extreme = np.full_like(x, 100)
    out = apply(extreme, mapping)
    lo, hi = np.asarray(mapping["bounds"])
    assert np.all(out >= lo[:, None, None])
    assert np.all(out <= hi[:, None, None] + 1e-6)


def test_invalid_shapes_and_methods_fail():
    x, y = sample(h=6, w=7)
    with pytest.raises(ValueError):
        fit(x, y, np.ones((6, 6), bool), METHODS[0])
    with pytest.raises(ValueError):
        fit(x, y, np.ones((6, 7), bool), "unknown")
    with pytest.raises(ValueError):
        apply(np.zeros((3, 6, 7), dtype="float32"), {"method": METHODS[0]})
