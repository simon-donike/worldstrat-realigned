import cv2
import numpy as np

from worldstrat_realigned.registration import prepare_hr, register, warp


def test_prepare_hr_noninteger_shape_and_mask():
    hr = np.arange(4 * 20 * 21, dtype=np.float32).reshape(4, 20, 21)
    mask = np.ones((20, 21), dtype=bool)
    mask[:2] = False
    proxy, valid = prepare_hr(hr, mask, (7, 8))
    assert proxy.shape == (4, 7, 8)
    assert valid.shape == (7, 8)
    assert valid.dtype == bool
    assert valid.sum() < valid.size


def test_subpixel_translation_registration():
    rng = np.random.default_rng(4)
    base = rng.random((4, 96, 101), dtype=np.float32)
    # Smooth textured content gives phase correlation a well-conditioned peak.
    base = np.stack([cv2.GaussianBlur(x, (0, 0), 2) for x in base])
    known = np.array([[1.0, 0.0, 2.35], [0.0, 1.0, -1.7]], dtype=np.float64)
    moved, _ = warp(base, None, known, base.shape[1:])
    matrix, metrics = register(base, moved, np.ones(base.shape[1:], dtype=bool))
    assert abs(matrix[0, 2] - known[0, 2]) < 0.35
    assert abs(matrix[1, 2] - known[1, 2]) < 0.35
    assert metrics["ncc_after"] is None or metrics["ncc_after"] >= (
        metrics["ncc_before"] or -1
    )


def test_warp_hr_uses_anisotropic_scale_and_mask():
    x = np.zeros((1, 20, 30), dtype=np.float32)
    x[:, 5:10, 7:12] = 1
    y, mask = warp(
        x, np.ones(x.shape[1:], bool), np.array([[1, 0, 0], [0, 1, 0]], float), (10, 15)
    )
    assert y.shape == x.shape
    assert mask.shape == x.shape[1:]
    assert y.max() > 0.5


def test_smooth_warp_improves_independent_matches_and_transfers_to_hr():
    h, w = 160, 164
    rng = np.random.default_rng(42)
    base = np.stack(
        [
            cv2.GaussianBlur(x, (0, 0), 1)
            for x in rng.random((4, h, w), dtype=np.float32)
        ]
    )
    y, x = np.indices((9, 9))
    field = np.stack(
        [0.6 * np.cos(2 * np.pi * x / 9), 0.3 * np.cos(2 * np.pi * y / 9)], axis=-1
    )
    known = np.array([[1, 0, 1.34], [0, 1, -0.82]], float)
    moved, _ = warp(base, None, known, (h, w), field)
    matrix, rec = register(base, moved, None)
    assert rec["registration_method"] == "local"
    assert rec["residual_median_lr"] < 0.3
    assert rec["registration_reliable"]
    assert rec["ncc_after"] > 0.95
    # Compare recovery against a known non-integer scale on a larger grid.
    high = np.stack([cv2.resize(b, (409, 375)) for b in base])
    expected, _ = warp(high, None, known, (h, w), field)
    affine, _ = warp(high, None, matrix, (h, w))
    recovered, mask = warp(high, None, matrix, (h, w), rec["inverse_field_lr"])
    assert np.mean(abs(expected - recovered)[:, mask]) < np.mean(
        abs(expected - affine)[:, mask]
    )
