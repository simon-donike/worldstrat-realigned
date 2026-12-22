import cv2
import numpy as np
import pytest

from worldstrat_realigned.bench_backprojection import METHODS, refine


def _degrade(x, shape):
    return np.stack(
        [cv2.resize(b, (shape[1], shape[0]), interpolation=cv2.INTER_AREA) for b in x]
    )


def test_methods_reduce_fit_error_without_mutating_input():
    rng = np.random.default_rng(12)
    hr = rng.uniform(0.05, 0.8, (4, 65, 73)).astype(np.float32)
    hr += np.indices(hr.shape[1:])[0][None] * 0.001
    degrade = lambda x: _degrade(x, (13, 15))
    lr = degrade(hr) * np.array([1.1, 0.9, 1.05, 0.95], np.float32)[:, None, None]
    mask = np.ones(lr.shape[1:], bool)
    original = hr.copy()
    for method in METHODS:
        out, d = refine(hr, lr, mask, method, degrade)
        assert out.shape == hr.shape and out.dtype == np.float32
        assert np.isfinite(out).all()
        assert d["method"] == method
        assert np.array_equal(hr, original)
        if method != "identity":
            assert d["fit_mae_after"] < d["fit_mae_before"]


def test_fit_mask_is_the_only_observation_support():
    rng = np.random.default_rng(8)
    hr = rng.uniform(0.1, 0.9, (4, 48, 52)).astype(np.float32)
    degrade = lambda x: _degrade(x, (8, 9))
    lr = degrade(hr)
    mask = np.zeros(lr.shape[1:], bool)
    mask[::2, ::2] = True
    changed = lr.copy()
    changed[:, ~mask] += 100.0
    a, da = refine(hr, lr, mask, "backprojection", degrade)
    b, db = refine(hr, changed, mask, "backprojection", degrade)
    assert np.array_equal(a, b)
    assert da["fit_mae_after"] == pytest.approx(db["fit_mae_after"])


def test_invalid_method_and_shapes_fail_loudly():
    hr = np.zeros((4, 20, 20), np.float32)
    lr = np.zeros((4, 5, 5), np.float32)
    with pytest.raises(ValueError, match="Unknown"):
        refine(
            hr, lr, np.ones((5, 5), bool), "supermagic", lambda x: _degrade(x, (5, 5))
        )
    with pytest.raises(ValueError, match="fit_mask"):
        refine(hr, lr, np.ones((4, 4), bool), "identity", lambda x: _degrade(x, (5, 5)))


def test_hr_valid_blocks_updates_and_empty_mask_is_identity():
    hr = np.full((4, 20, 20), 0.4, np.float32)
    degrade = lambda x: _degrade(x, (5, 5))
    lr = degrade(hr) + 0.1
    mask = np.ones((5, 5), bool)
    valid = np.ones((20, 20), bool)
    valid[:4] = False
    out, d = refine(hr, lr, mask, "additive_smooth", degrade, hr_valid=valid)
    assert np.array_equal(out[:, :4], hr[:, :4])
    assert d["fit_pixels"] == 25
    same, empty = refine(hr, lr, np.zeros((5, 5), bool), "backprojection", degrade)
    assert np.array_equal(same, hr)
    assert empty["reason"] == "empty_fit_mask"


def test_adjoint_handles_fractional_anisotropic_grid_and_reduces_error():
    rng = np.random.default_rng(42)
    true_hr = rng.uniform(0.05, 0.8, (4, 37, 53)).astype(np.float32)
    true_hr += cv2.GaussianBlur(true_hr, (0, 0), 2) * 0.2
    degrade = lambda x: _degrade(x, (7, 11))
    target = degrade(true_hr)
    initial = true_hr + 0.07
    mask = np.ones(target.shape[1:], bool)
    out, diagnostics = refine(initial, target, mask, "adjoint", degrade)
    assert diagnostics["scale_aware"] is True
    assert diagnostics["fit_mae_after"] < diagnostics["fit_mae_before"]
    assert np.mean(np.abs(degrade(out) - target)) < np.mean(
        np.abs(degrade(initial) - target)
    )
    assert np.isfinite(out).all()


def test_adjoint_does_not_read_withheld_target_pixels():
    rng = np.random.default_rng(7)
    hr = rng.uniform(0.1, 0.8, (4, 31, 47)).astype(np.float32)
    degrade = lambda x: _degrade(x, (6, 9))
    target = degrade(hr)
    fit = np.zeros(target.shape[1:], bool)
    fit[::2, ::2] = True
    withheld = target.copy()
    withheld[:, ~fit] += 10.0
    a, _ = refine(hr, target, fit, "adjoint", degrade)
    b, _ = refine(hr, withheld, fit, "adjoint", degrade)
    assert np.array_equal(a, b)


def test_inverse_cubic_reproduces_masked_residual_on_fractional_grids():
    rng = np.random.default_rng(42)
    hr = rng.uniform(0.1, 0.6, (4, 117, 153)).astype("float32")
    area = lambda x: _degrade(x, (17, 26))
    target = area(hr) + rng.uniform(-0.02, 0.02, (4, 17, 26)).astype("float32")
    fit = np.indices((17, 26))[0] < 9
    target[:, ~fit] = np.nan
    full, stats = refine(hr, target, fit, "cubic_inverse", area)
    half, _ = refine(hr, target, fit, "cubic_half", area)
    assert stats["fit_mae_after"] < 1e-6
    np.testing.assert_allclose(area(full)[:, ~fit], area(hr)[:, ~fit], atol=1e-6)
    np.testing.assert_allclose((hr + full) / 2, half, atol=1e-7)
