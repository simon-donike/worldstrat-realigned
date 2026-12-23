"""Protect the reviewed public gallery and its paired preview assets."""

import json
from datetime import date
from math import isclose
from pathlib import Path

from PIL import Image

DOCS = Path(__file__).resolve().parents[1] / "docs"

SHOWCASE = {
    "Landcover-771274": (
        "Urban district",
        "Find the oval track near the top and the two bright roofs beside the rail lines on the right.",
    ),
    "Landcover-770179": (
        "Snowy city",
        "Follow the street grid between the broad rail corridor on the left and the winding river on the right.",
    ),
    "Landcover-975316": (
        "Desert",
        "Trace the pale ridges across the red soil in South Australia.",
    ),
    "Landcover-750496": (
        "Wetland",
        "Trace the channel between the dark pools and the ridges of vegetation.",
    ),
    "Landcover-776611": (
        "Colorado suburb",
        "Follow the curved streets past the rows of roofs in the center.",
    ),
    "Landcover-730059": (
        "Farmland",
        "Follow the road across the lower half of the fields. Look for the narrow tracks that meet it.",
    ),
    "Landcover-771485": (
        "Town edge",
        "Follow the diagonal road where closely spaced roofs give way to open ground.",
    ),
    "Landcover-1568936": (
        "Forest",
        "Compare the straight edges of the clearings with the uneven texture of the surrounding canopy.",
    ),
}


def gallery_data():
    payload = (DOCS / "data.js").read_text().split("= ", 1)[1].rstrip(";\n")
    return json.loads(payload)


def test_spectral_band_metrics_match_the_release_and_scene_proxies():
    data = gallery_data()
    # Per-band medians from metadata_full.parquet across all 3,903 selected visits.
    medians = data["medianPerBand"]
    assert {
        code: (
            round(row["mae"], 5),
            round(row["rmse"], 5),
            round(row["bias"], 5),
            round(row["correlation"], 3),
        )
        for code, row in medians.items()
    } == {
        "B04": (0.01119, 0.01666, 0.00014, 0.915),
        "B03": (0.00993, 0.01447, 0.00009, 0.883),
        "B02": (0.00752, 0.01156, -0.00005, 0.887),
        "B08": (0.02749, 0.03716, -0.00027, 0.699),
    }
    for scene in data["scenes"]:
        bands = scene["perBand"]
        assert bands.keys() == medians.keys()
        assert isclose(sum(row["mae"] for row in bands.values()) / 4, scene["proxyMae"])
        for row in bands.values():
            assert abs(row["bias"]) <= row["mae"] <= row["rmse"]
            assert -1 <= row["correlation"] <= 1


def test_published_gallery_has_matching_images_and_captions():
    data = gallery_data()
    scenes = data["scenes"]
    assert data["curated"]
    assert "projection" not in data
    assert [s["id"] for s in scenes] == list(SHOWCASE)
    assert len({s["title"] for s in scenes}) == 8
    opening = scenes[0]
    assert opening["id"] == "Landcover-771274"
    assert opening["qualityCategory"] == "tight"
    html = (DOCS / "index.html").read_text()
    for layer, stage in (
        ("before", "lr"),
        ("center-image", "after"),
        ("after", "native"),
    ):
        image = html.split(f'<img id="{layer}"', 1)[1].split(">", 1)[0]
        assert f'src="{opening["path"]}-{stage}.webp' in image
    assert f'--focus-y:{opening["focusY"]}%' in html
    for scene in scenes:
        assert (scene["title"], scene["landmark"]) == SHOWCASE[scene["id"]]
        assert scene["hasNir"] and scene["split"] == "train"
        assert scene["qualityCategory"] in {"review", "balanced", "tight"}
        assert scene["passed"] == (not scene["flags"])
        if scene["id"] == "Landcover-776611":
            assert scene["flags"] == ["spectral_angle"]
            assert 39.52 < scene["lat"] < 39.53 and -105.02 < scene["lon"] < -105.01
        else:
            assert scene["passed"]
        gap = date.fromisoformat(scene["lrDate"]) - date.fromisoformat(scene["hrDate"])
        assert abs(gap.days) <= 1
        assert scene["residual"] < min(scene["residualBefore"], 0.15)
        assert not any(key.startswith("projection") for key in scene)
        for view in (
            "lr",
            "native",
            "initial",
            "registered",
            "before",
            "after",
            "thumb",
        ):
            rgb = DOCS / f"{scene['path']}-{view}.webp"
            nir = DOCS / f"{scene['path']}-{view}-nir.webp"
            assert rgb.read_bytes() != nir.read_bytes()
            for path in (rgb, nir):
                with Image.open(path) as preview:
                    assert preview.format == "WEBP"
                    assert preview.size == (
                        (240, 240) if view == "thumb" else (900, 900)
                    )
                    preview.verify()


def test_explorer_opens_on_release_rasters_and_only_changes_bands_manually():
    html = (DOCS / "index.html").read_text()
    script = (DOCS / "site.js").read_text()
    assert 'data-mode="input" aria-pressed="true"' in html
    assert "input: ['lr', 'after', 'native'" in script
    assert 'id="middle">Aligned SPOT' in html
    assert 'id="right">Native SPOT' in html
    assert (
        "registration: ['initial', 'registered', 'Native SPOT', 'Aligned SPOT'"
        in script
    )
    assert "radiometry: ['before', 'after'" in script
    viewer = html.split('id="viewer"', 1)[1].split('id="footprint-overlay"', 1)[0]
    assert viewer.count('type="range"') == 1
    assert 'id="compare-slider"' in viewer
    assert 'min="7" max="93" value="50"' in viewer
    style = (DOCS / "style.css").read_text()
    assert "--split-left:calc(var(--position) - var(--half-strip))" in style
    assert "--split-right:calc(var(--position) + var(--half-strip))" in style
    for name in ("rgb", "nir"):
        assert f'data-band="{name}"' in html
    assert "setInterval" not in script
    for obsolete in ('data-mode="match"', 'data-mode="projection"', "band-cycle"):
        assert obsolete not in html
