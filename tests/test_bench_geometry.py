import cv2
import numpy as np

from worldstrat_realigned.bench_geometry import METHODS, match
from worldstrat_realigned.registration import warp


def _scene(seed=7):
    rng = np.random.default_rng(seed)
    x = rng.random((4, 96, 101), dtype=np.float32)
    x = np.stack([cv2.GaussianBlur(b, (0, 0), 1.4) for b in x])
    matrix = np.array([[1, 0, 2.2], [0, 1, -1.3]], dtype=float)
    moved, _ = warp(x, None, matrix, x.shape[1:])
    return x, moved, np.ones(x.shape[1:], bool), matrix


def test_ecc_methods_return_forward_subpixel_matrix():
    src, dst, valid, expected = _scene()
    for method in ("ecc_translation", "ecc_affine"):
        matrix, field, diagnostics = match(src, dst, valid, method)
        assert field is None
        assert diagnostics["success"]
        assert matrix.shape == (2, 3)
        assert np.linalg.norm(matrix[:, 2] - expected[:, 2]) < 0.6


def test_methods_are_explicit_and_dense_has_safe_failure_or_field():
    src, dst, valid, _ = _scene()
    assert "sift_ransac" in METHODS and "dense_local" in METHODS
    matrix, field, diagnostics = match(src, dst, valid, "dense_local")
    assert diagnostics["success"] is False or (matrix is not None and len(field) == 162)
    assert all(
        isinstance(v, (bool, int, float, str, type(None), list))
        for v in diagnostics.values()
    )


def test_invalid_method_and_sparse_mask_fail_explicitly():
    src, dst, _, _ = _scene()
    try:
        match(src, dst, np.zeros(src.shape[1:], bool), "ecc_translation")
    except ValueError as exc:
        assert "64" in str(exc)
    else:
        raise AssertionError("sparse input should fail")
    try:
        match(src, dst, np.ones(src.shape[1:], bool), "unknown")
    except ValueError as exc:
        assert "unknown geometry method" in str(exc)
    else:
        raise AssertionError("unknown method should fail")
