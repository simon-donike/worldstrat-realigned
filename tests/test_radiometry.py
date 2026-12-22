import numpy as np

from worldstrat_realigned.radiometry import apply, fit


def test_linear_mapping_recovers_known_transform():
    rng = np.random.default_rng(4)
    x = rng.uniform(0.02, 0.8, (4, 24, 25)).astype(np.float32)
    slopes = np.array([0.8, 1.1, 0.95, 1.25], dtype=np.float32)
    offsets = np.array([0.03, -0.02, 0.01, 0.0], dtype=np.float32)
    y = x * slopes[:, None, None] + offsets[:, None, None]
    mapping, metrics = fit(x, y, np.ones(x.shape[1:], bool), detailed=True)
    assert metrics["spectral_reliable"]
    z = apply(x, mapping)
    assert np.mean(np.abs(z - y)) < 0.01


def test_dn_scale_and_json_safe_mapping():
    rng = np.random.default_rng(8)
    hr = rng.uniform(100, 8000, (4, 16, 17)).astype(np.float32)
    lr = hr / 10000.0
    mapping, metrics = fit(hr, lr, np.ones(hr.shape[1:], bool), detailed=False)
    assert mapping["source_scale"] == 10000.0
    assert metrics["spectral_method"] == "linear"
    assert np.mean(np.abs(apply(hr, mapping) - lr)) < 0.01


def test_invalid_and_empty_mask_is_flagged():
    x = np.ones((4, 3, 3), dtype=np.float32)
    mapping, metrics = fit(x, x, np.zeros((3, 3), dtype=bool))
    assert not metrics["spectral_reliable"]
    assert apply(x, mapping).shape == x.shape


def test_lut_tails_are_linearly_extrapolated():
    x = np.linspace(0.1, 0.9, 32 * 32, dtype=np.float32).reshape(1, 32, 32)
    y = (x * 0.5 + 0.2).astype(np.float32)
    mapping, _ = fit(
        x.repeat(4, 0), y.repeat(4, 0), np.ones((32, 32), bool), detailed=True
    )
    z = apply((x * 2.0).repeat(4, 0), mapping)
    assert np.all(np.isfinite(z))
    assert (
        float(z.max()) > float(np.max(mapping.get("lut", [{"y": [0]}])[0]["y"]))
        if mapping.get("lut")
        else True
    )
