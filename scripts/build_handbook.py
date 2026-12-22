"""Render the independent, offline handbook and its legacy page redirects."""

import argparse
import html
import json
import re
import shutil
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "handbook"
DOCS = ROOT / "docs"

# Slug, navigation group, short title, heading, introduction, additional assets.
PAGES = [
    (
        "index",
        "Getting started",
        "Overview",
        "WorldStrat Realigned",
        "Version 1.1.0 pairs 3,928 Sentinel-2 observations with higher-resolution SPOT targets for single-image super-resolution. Each pair comes with a score from 0 to 1.",
        ["overview.css", "overview.js"],
    ),
    (
        "guide",
        "Getting started",
        "Build and load",
        "Build and load the dataset",
        "Build a 64-scene pilot or the full release. Choose a minimum score or a single band, inspect a pair with NumPy and load matched PyTorch crops.",
        [],
    ),
    (
        "pipeline",
        "Dataset construction",
        "Build pipeline",
        "From source images to pairs",
        "Follow a scene through the full build, from the original WorldStrat archives to the GeoTIFFs, masks and tables in a portable release.",
        ["pipeline.css", "pipeline.js"],
    ),
    (
        "selection",
        "Dataset construction",
        "Masks and selection",
        "Choosing a Sentinel-2 visit",
        "Compare all 16 observations of a wetland scene. See how clouds, missing pixels, acquisition dates and matching errors affect the choice.",
        ["selection.css", "assets/selection-data.js", "selection.js"],
    ),
    (
        "alignment",
        "Dataset construction",
        "Registration and color",
        "Registration and color",
        "Follow the SPOT target from its published bounds to the Sentinel-2 reference grid. Learn which geometric and spectral corrections the pipeline accepts.",
        [],
    ),
    (
        "lab",
        "Dataset construction",
        "Image lab",
        "Image lab",
        "Inspect one pair before and after registration. Trace the local corrections and compare the errors left in each band.",
        ["lab.css", "lab.js"],
    ),
    (
        "manifest",
        "Reference",
        "Pair manifest",
        "Pair manifest",
        "Filter by land cover, rank by quality and look up fields in the 34-column pair index, the full diagnostic record and the revisit table.",
        [],
    ),
    (
        "metrics",
        "Reference",
        "Quality metrics",
        "Quality metrics",
        "See how the score combines spatial, spectral and temporal agreement. Try the three quality presets or a custom cutoff on any split.",
        [
            "outcomes.css",
            "outcomes-data.js",
            "outcomes.js",
            "quality-retention.css",
            "quality-retention.js",
            "quality-retention-ui.js",
        ],
    ),
    (
        "benchmarks",
        "Reference",
        "Benchmarks",
        "Method benchmarks",
        "Compare the experiments that informed the build. The protocols cover geometry, color, fine detail and the number of scenes each method can process.",
        [],
    ),
]
LEGACY = ("guide", "alignment", "metrics", "manifest", "benchmarks")
PATHS = {
    "menu": "M3 5h18M3 12h18M3 19h18",
    "search": "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6",
    "index": "M3 4q6-2 9 1 3-3 9-1v15q-6-2-9 1-3-3-9-1ZM12 5v15",
    "guide": "M4 4h16q1 0 1 1v14q0 1-1 1H4q-1 0-1-1V5q0-1 1-1Zm3 5 3 3-3 3m6 0h4",
    "pipeline": "M3 3h7v6H3ZM14 15h7v6h-7ZM6.5 9v7q0 2 2 2H14M14 6h6m-3-3 3 3-3 3",
    "selection": "M3 6l9-4 9 4-9 4Zm0 6 9 4 9-4M3 18l9 4 9-4",
    "alignment": "M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0ZM12 1v6m0 10v6M1 12h6m10 0h6M12 12h.1",
    "lab": "M4 3h16q1 0 1 1v16q0 1-1 1H4q-1 0-1-1V4q0-1 1-1ZM3 17l5-5 4 4 4-6 5 6M10 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0Z",
    "manifest": "M3 4h18v16H3Zm0 5h18M3 14h18M9 9v11",
    "metrics": "M3 20h18M5 16v-6m7 6V3m7 13v-4",
    "benchmarks": "M4 3v18h17M8 14l4-5 3 3 6-7m-6 0h6v6",
    "quote": "M3 5h7v7l-4 7H3l3-7H3ZM14 5h7v7l-4 7h-3l3-7h-3Z",
    "license": "M5 4V3h10l4 4v14H5ZM14 3v6h5M9 12h6m-6 4h6",
    "external": "M6 18 18 6M7 6h11v11",
    "right": "m9 6 6 6-6 6",
    "code": "m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16",
}


def icon(key):
    return f'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="{PATHS[key]}"/></svg>'


def nav(current):
    items = []
    previous = None
    for slug, group, title, *_ in PAGES:
        if group != previous:
            items.append(f"<strong>{group}</strong>")
            previous = group
        active = ' aria-current="page"' if slug == current else ""
        items.append(f'<a href="{slug}.html"{active}>{icon(slug)}{title}</a>')
    return "\n".join(items)


def paging(index):
    items = []
    for offset, label, arrow in ((-1, "Previous", "←"), (1, "Next", "→")):
        position = index + offset
        if 0 <= position < len(PAGES):
            slug, _, title, *_ = PAGES[position]
            items.append(
                f'<a class="{label.lower()}" href="{slug}.html"><small>{label}</small>{title} <span>{arrow}</span></a>'
            )
    return "".join(items)


def search_entries(slug, title, body):
    # Section labels also define the table of contents and search destinations.
    entries = []
    matches = list(
        re.finditer(r'<(?:section|h3) id="([^"]+)" data-nav="([^"]+)"', body)
    )
    for i, match in enumerate(matches):
        anchor, label = match.groups()
        stop = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        content = body[match.end() : stop].split(">", 1)[1]
        content = re.sub(r"<(svg|math)\b.*?</\1>", " ", content, flags=re.S)
        plain = html.unescape(re.sub(r"<[^>]*>", " ", content))
        entries.append(
            [
                f"{slug}.html#{anchor}",
                title,
                html.unescape(label),
                " ".join(plain.split()),
            ]
        )
    if not entries:
        raise ValueError(f"{slug} has no navigation sections")
    return entries


def render():
    template = Template((SOURCE / "layout.html").read_text())
    icons = {k: icon(k) for k in PATHS}
    icons["github"] = (SOURCE / "github.svg").read_text()
    result = {"worldstrat.bib": (DOCS / "worldstrat.bib").read_text()}
    search = []
    for i, (slug, group, title, heading, intro, assets) in enumerate(PAGES):
        body = (SOURCE / f"{slug}.content.html").read_text()
        if slug == "metrics":
            body = body.replace(
                "<!-- outcomes -->", (SOURCE / "outcomes.content.html").read_text()
            )
        entries = search_entries(slug, title, body)
        search.append([slug + ".html", title, heading, intro])
        search.extend(entries)
        outline = "".join(
            f'<a href="#{url.split("#")[1]}">{html.escape(label)}</a>'
            for url, _, label, _ in entries
        )
        resources = "\n  ".join(
            (
                f'<link rel="stylesheet" href="{a}">'
                if a.endswith(".css")
                else f'<script defer src="{a}"></script>'
            )
            for a in assets
        )
        result[slug + ".html"] = template.substitute(
            **icons,
            lab_attribute=" data-handbook-lab" if slug == "lab" else "",
            heading=heading,
            title=title,
            group=group,
            current=title,
            description=html.escape(intro),
            navigation=nav(slug),
            pagination=paging(i),
            outline=outline,
            resources=f"  {resources}\n" if resources else "",
            content=body,
        )
    result["search-index.js"] = (
        "window.HANDBOOK_SEARCH = "
        + json.dumps(search, ensure_ascii=False, separators=(",", ":"))
        + ";\n"
    )
    return result


def redirect(slug):
    target = f"handbook/{slug}.html"
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<title>WorldStrat Realigned documentation</title>
<script>location.replace("{target}" + location.search + location.hash)</script>
<noscript><meta http-equiv="refresh" content="0;url={target}"></noscript>
</head><body><a href="{target}">Open the documentation</a></body></html>
"""


def build(output=None):
    """Refresh the bundled pages, or produce an independent static site."""
    bundled = DOCS / "handbook"
    target = bundled if output is None else Path(output)
    if target.resolve() != bundled.resolve():
        if target.resolve() == DOCS.resolve():
            raise ValueError("Choose a separate output directory for the handbook")
        target.mkdir(parents=True, exist_ok=True)
        for directory in ("assets", "figures"):
            shutil.copytree(bundled / directory, target / directory, dirs_exist_ok=True)
        for pattern in ("*.js", "*.css", "*.svg", "*.csv"):
            for resource in bundled.glob(pattern):
                if resource.name != "search-index.js":
                    shutil.copyfile(resource, target / resource.name)
    # Keep the downloadable notebooks beside the rendered handbook. The
    # repository root is the source of truth so the site cannot serve stale
    # examples after a notebook edit.
    notebook_target = target / "notebooks"
    notebook_target.mkdir(parents=True, exist_ok=True)
    for notebook in sorted((ROOT / "notebooks").glob("*.ipynb")):
        shutil.copyfile(notebook, notebook_target / notebook.name)
    for name, content in render().items():
        (target / name).write_text(content)
    if output is None:
        for name in LEGACY:
            (DOCS / f"{name}.html").write_text(redirect(name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Build just the standalone docs to this directory"
    )
    build(parser.parse_args().output)
