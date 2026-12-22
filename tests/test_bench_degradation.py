import numpy as np
import pytest

from worldstrat_realigned.bench_degradation import degrade


def test_area_and_mtf_are_deterministic_and_preserve_bands():
    hr = np.arange(4 * 12 * 15, dtype=np.float32).reshape(4, 12, 15) / 100
    area = degrade(hr, (4, 5), "area")
    mtf = degrade(hr, (4, 5), "mtf", blur_sigma=0.6)
    assert area.shape == mtf.shape == (4, 4, 5)
    assert np.allclose(area, degrade(hr, (4, 5), "area"))
    assert np.mean(abs(area - mtf)) > 0


def test_invalid_or_optional_opensr_is_explicit():
    hr = np.zeros((4, 10, 10), dtype=np.float32)
    with pytest.raises(ValueError):
        degrade(hr, (4, 5), "unknown")
    try:
        result = degrade(hr, (5, 5), "opensr")
    except RuntimeError as exc:
        assert "opensr-degradation" in str(exc)
    else:
        assert result.shape == (4, 5, 5)
