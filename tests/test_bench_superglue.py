import numpy as np
import torch

from worldstrat_realigned import bench_superglue


def test_gray_is_contrast_normalised_and_shape_stable():
    x = np.stack([np.arange(24, dtype=np.float32).reshape(4, 6)] * 4)
    y = bench_superglue._gray(x, np.ones((4, 6), bool))
    assert y.dtype == np.uint8
    assert y.shape == (4, 6)
    assert y.max() > y.min()


def test_missing_optional_dependency_is_json_safe(monkeypatch):
    monkeypatch.setattr(
        bench_superglue,
        "_load",
        lambda _: (_ for _ in ()).throw(RuntimeError("optional missing")),
    )
    x = np.random.default_rng(1).random((4, 32, 32), dtype=np.float32)
    matrix, report = bench_superglue.match(x, x, np.ones((32, 32), bool))
    assert matrix is None
    assert report["status"] == "unavailable"
    assert report["matches"] == 0


def test_match_rejects_bad_shapes():
    x = np.zeros((4, 8, 8), np.float32)
    try:
        bench_superglue.match(x, x[:, :7], np.ones((8, 8), bool))
    except ValueError as exc:
        assert "equal spatial" in str(exc)
    else:
        raise AssertionError("bad shape was accepted")


def test_matches_supports_current_transformers_output_schema():
    class Output:
        keypoints = torch.tensor(
            [[[[0.10, 0.20], [0.30, 0.40]], [[0.20, 0.25], [0.35, 0.45]]]]
        )
        matches = torch.tensor([[[1, 0], [1, 0]]])
        matching_scores = torch.tensor([[[0.9, 0.8], [0.9, 0.8]]])
        mask = torch.tensor([[[1, 1], [1, 1]]])

    p0, p1, score = bench_superglue._matches(Output())
    assert p0.shape == p1.shape == (2, 2)
    assert np.allclose(score, [0.9, 0.8])
    assert np.allclose(p1, [[0.35, 0.45], [0.2, 0.25]])
    Output.matches[0, 0, 0] = -1
    assert len(bench_superglue._matches(Output())[0]) == 1
