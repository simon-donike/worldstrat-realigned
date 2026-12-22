import numpy as np
import pandas as pd

def test_benchmark_panel_uses_identical_finite_scenes():
    from scripts.site_results import _panel

    rows = pd.DataFrame(
        [
            dict(tile="a", variant="first", sam_deg=1.5, mae=0.1),
            dict(tile="a", variant="second", sam_deg=1.0, mae=0.2),
            dict(tile="b", variant="first", sam_deg=999, mae=0.3),
            dict(tile="b", variant="second", sam_deg=np.nan, mae=0.5),
        ]
    )
    stats = _panel(rows, {"first": "A", "second": "B"}, "sam_deg")
    assert stats == {"n": 1, "rows": [["A", 1.5, 0.1], ["B", 1.0, 0.2]]}
