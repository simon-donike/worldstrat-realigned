"""Protect the reviewed public gallery and its paired preview assets."""

import json
from datetime import date
from pathlib import Path

from PIL import Image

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


def test_published_gallery_has_matching_images_and_captions():
    docs = Path(__file__).resolve().parents[1] / "docs"
    payload = (docs / "data.js").read_text().split("= ", 1)[1].rstrip(";\n")
    data = json.loads(payload)
    scenes = data["scenes"]
    assert data["curated"]
    assert "projection" not in data
    assert [s["id"] for s in scenes] == list(SHOWCASE)
    assert len({s["title"] for s in scenes}) == 8
    opening = scenes[0]
    assert opening["id"] == "Landcover-771274"
    assert opening["qualityCategory"] == "tight"
    html = (docs / "index.html").read_text()
    for layer, stage in (("before", "lr"), ("center-image", "after"), ("after", "native")):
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
            rgb = docs / f"{scene['path']}-{view}.webp"
            nir = docs / f"{scene['path']}-{view}-nir.webp"
            assert rgb.read_bytes() != nir.read_bytes()
            for path in (rgb, nir):
                with Image.open(path) as preview:
                    assert preview.format == "WEBP"
                    assert preview.size == (
                        (240, 240) if view == "thumb" else (900, 900)
                    )
                    preview.verify()


def test_explorer_opens_on_release_rasters_and_only_changes_bands_manually():
    docs = Path(__file__).resolve().parents[1] / "docs"
    html = (docs / "index.html").read_text()
    script = (docs / "site.js").read_text()
    assert 'data-mode="input" aria-pressed="true"' in html
    assert "input: ['lr', 'after', 'native'" in script
    assert 'id="middle">Aligned SPOT' in html
    assert 'id="right">Native SPOT' in html
    assert "registration: ['initial', 'registered', 'Native SPOT', 'Aligned SPOT'" in script
    assert "radiometry: ['before', 'after'" in script
    viewer = html.split('id="viewer"', 1)[1].split('id="footprint-overlay"', 1)[0]
    assert viewer.count('type="range"') == 1
    assert 'id="compare-slider"' in viewer
    assert 'min="7" max="93" value="50"' in viewer
    style = (docs / "style.css").read_text()
    assert "--split-left:calc(var(--position) - var(--half-strip))" in style
    assert "--split-right:calc(var(--position) + var(--half-strip))" in style
    for name in ("rgb", "nir"):
        assert f'data-band="{name}"' in html
    assert "setInterval" not in script
    for obsolete in ('data-mode="match"', 'data-mode="projection"', 'band-cycle'):
        assert obsolete not in html
