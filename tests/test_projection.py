"""Numerical and masking checks for the native-grid back-projection step."""

import numpy as np
import pytest

from worldstrat_realigned.projection_metrics import area
from worldstrat_realigned import pipeline
from worldstrat_realigned.projection import (
    METHODS,
    VERSION,
    build,
    lift,
    project_encoded,
    solve,
)


def test_projection_version_tracks_baseline_pipeline():
    assert VERSION == f"{pipeline.VERSION}+projection.1"


@pytest.mark.parametrize(
    "shape,low", [((48, 64), (12, 16)), ((65, 61), (11, 9)), ((1054, 1054), (164, 152))]
)
def test_fractional_scaled_adjoint_identity(shape, low):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(1, *shape)).astype(np.float32)
    y = rng.normal(size=(1, *low)).astype(np.float32)
    left = np.sum(area(x, low) * y, dtype=float)
    right = np.sum(x * lift(y, shape), dtype=float) * np.prod(low) / np.prod(shape)
    assert left == pytest.approx(right, abs=2e-5, rel=1e-5)
    np.testing.assert_array_equal(lift(np.ones_like(y), shape), np.ones_like(x))


def test_opensr_block_means_and_texture():
    rng = np.random.default_rng(45)
    x = rng.uniform(0.25, 0.35, (4, 40, 52)).astype("float32")
    target = rng.uniform(0.15, 0.55, (4, 10, 13)).astype("float32")
    valid = np.ones(x.shape[1:], bool)
    clear = np.ones(target.shape[1:], bool)
    clear[:2] = False
    result, info = solve(x, valid, target, clear, method="adjoint")
    residual = target - x.reshape(4, 10, 4, 13, 4).mean(axis=(2, 4))
    residual[:, ~clear] = 0
    expected = x + residual.repeat(4, axis=1).repeat(4, axis=2)
    np.testing.assert_allclose(result, expected, atol=2e-7)
    assert info["steps"] == 1 and info["converged"]


@pytest.mark.parametrize("method", METHODS)
def test_projection_is_masked_quantized_and_repeatable(method):
    rng = np.random.default_rng(4)
    hr = rng.integers(2100, 2400, (4, 72, 81), dtype="uint16")
    valid = np.ones(hr.shape[1:], bool)
    valid[0] = False
    hr[:, 0] = 0
    lr = rng.uniform(0.31, 0.38, (4, 11, 12)).astype("float32")
    qa = np.zeros((11, 12), "uint8")
    qa[0] = 8
    qa[4:7, 3:7] = [1, 2, 4, 8]
    saved = hr.copy(), lr.copy(), qa.copy()
    actual, stats = project_encoded(hr, valid, lr, qa, method=method)
    for old, new in zip(saved, (hr, lr, qa)):
        np.testing.assert_array_equal(old, new)
    assert actual.dtype == np.uint16 and not actual[:, ~valid].any()
    assert stats["projection_pixels"] == np.sum(qa == 0)
    assert stats["projection_mae_after"] < 3e-5
    assert stats["projection_sam_after"] < 0.01
    changed = lr.copy()
    changed[:, qa != 0] = np.nan
    other, repeat = project_encoded(hr, valid, changed, qa, method=method)
    np.testing.assert_array_equal(other, actual)
    assert stats == repeat
    unmeasured, stats = project_encoded(hr, valid, lr, np.ones_like(qa), method=method)
    np.testing.assert_array_equal(unmeasured, hr)
    assert stats["projection_mae_after"] is None
    assert stats["projection_steps"] == 0


def test_constrained_solve_reports_unattainable_target():
    x = np.full((4, 40, 40), 0.2, "float32")
    target = np.full((4, 10, 10), 1.25, "float32")
    target[:, 0, 0] = -1
    out, info = solve(
        x,
        np.ones((40, 40), bool),
        target,
        np.ones((10, 10), bool),
        method="adjoint",
        max_steps=3,
    )
    assert out.min() == 0 and out.max() == pytest.approx(1.25)
    assert not info["converged"] and info["steps"] == 3
    assert info["initial_clip_fraction"] > 0
    with pytest.raises(ValueError):
        solve(
            x, np.ones((40, 40), bool), target, np.ones((9, 9), bool), method="adjoint"
        )


def test_reject_same_experiment_as_baseline(tmp_path):
    with pytest.raises(ValueError):
        build(tmp_path, tmp_path)
