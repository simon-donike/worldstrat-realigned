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
    "Landcover-771889": (
        "Suburb",
        "Trace the curved road along the edge of the grassland. Look for the small roofs and gardens to its right.",
    ),
    "Landcover-771485": (
        "Town edge",
        "Follow the diagonal road where closely spaced roofs give way to open ground.",
    ),
    "Landcover-770179": (
        "Snowy city",
        "Follow the street grid between the broad rail corridor on the left and the winding river on the right.",
    ),
    "Landcover-1568936": (
        "Forest",
        "Compare the straight edges of the clearings with the uneven texture of the surrounding canopy.",
    ),
    "Landcover-750496": (
        "Wetland",
        "Trace the channel between the dark pools and the ridges of vegetation.",
    ),
    "Landcover-730059": (
        "Farmland",
        "Follow the road across the lower half of the fields. Look for the narrow tracks that meet it.",
    ),
    "Landcover-1210235": (
        "Ice field",
        "Find the dark fractures near the center. The fine streaks in the ice are easiest to see on the right.",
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
    assert {s["settlement"] for s in scenes[:4]} == {
        "Urban: Centre",
        "Urban: Dense",
        "Urban: Semi-dense",
        "Urban: Suburban",
    }
    for scene in scenes:
        assert (scene["title"], scene["landmark"]) == SHOWCASE[scene["id"]]
        assert scene["hasNir"] and scene["split"] == "train"
        assert scene["qualityCategory"] in {"review", "balanced", "tight"}
        assert scene["passed"] and not scene["flags"]
        gap = date.fromisoformat(scene["lrDate"]) - date.fromisoformat(scene["hrDate"])
        assert abs(gap.days) <= 1
        assert scene["residual"] < min(scene["residualBefore"], 0.15)
        assert not any(key.startswith("projection") for key in scene)
        for view in (
            "lr",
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
    assert "input: ['lr', 'after'" in script
    assert "radiometry: ['before', 'after'" in script
    for name in ("rgb", "nir"):
        assert f'data-band="{name}"' in html
    assert "setInterval" not in script
    for obsolete in ('data-mode="match"', 'data-mode="projection"', 'band-cycle'):
        assert obsolete not in html
