import cv2
import numpy as np

from worldstrat_sisr.registration import prepare_hr, register, warp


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
