"""Public links, local assets, and the standalone technical documentation."""

import csv
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

from scripts import build_handbook

DOCS = Path(__file__).resolve().parents[1] / "docs"
BOOK = DOCS / "handbook"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.ids = set()
        self.references = []
        self.feed(path.read_text())

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if "id" in attrs:
            assert attrs["id"] not in self.ids, (self.path, attrs["id"])
            self.ids.add(attrs["id"])
        for attr in ("href", "src", "srcset"):
            if attr not in attrs:
                continue
            url = urlsplit(attrs[attr])
            if url.scheme or url.netloc:
                assert tag == "a", (self.path, attrs[attr])
                continue
            self.references.append(url)


def test_handbook_is_reproducible_and_standalone(tmp_path):
    build_handbook.build(tmp_path)
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (BOOK / path.relative_to(tmp_path)).read_bytes()
    assert not (tmp_path / "site.js").exists()
    assert not (tmp_path / "data.js").exists()
    pages = {path: Page(path) for path in tmp_path.glob("*.html")}
    assert len(pages) == len(build_handbook.PAGES)
    for page in pages.values():
        for url in page.references:
            target = (tmp_path / url.path).resolve() if url.path else page.path
            assert target.is_relative_to(tmp_path), (page.path, url)
            assert target.is_file(), (page.path, url)
            if url.fragment:
                assert url.fragment in pages[target].ids, (page.path, url)
    entries = read_data(tmp_path / "search-index.js")
    for href, *_ in entries:
        url = urlsplit(href)
        page = pages[tmp_path / url.path]
        if url.fragment:
            assert url.fragment in page.ids


def read_data(path):
    return json.loads(path.read_text().split(" = ", 1)[1].strip().removesuffix(";"))


def test_marketing_links_and_legacy_bookmarks():
    home = Page(DOCS / "index.html")
    for url in home.references:
        target = (DOCS / url.path).resolve() if url.path else home.path
        assert target.is_relative_to(DOCS) and target.is_file(), url
        if url.fragment:
            page = home if target == home.path else Page(target)
            assert url.fragment in page.ids, url
    for slug in build_handbook.LEGACY:
        old_page = (DOCS / f"{slug}.html").read_text()
        assert old_page == build_handbook.redirect(slug)
        assert "location.search + location.hash" in old_page


def test_notebook_downloads_work_from_both_sites(tmp_path):
    build_handbook.build(tmp_path)
    home = Page(DOCS / "index.html")
    guide = Page(tmp_path / "guide.html")
    notebooks = sorted((DOCS.parent / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 2
    for path in notebooks:
        download = "notebooks/" + path.name
        assert any(url.path == "handbook/" + download for url in home.references)
        assert any(url.path == download for url in guide.references)
        assert (tmp_path / download).read_bytes() == path.read_bytes()
        cells = json.loads(path.read_text())["cells"]
        assert len({cell["id"] for cell in cells}) == len(cells)
        for cell in cells:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")


def test_handbook_examples_and_chart_totals():
    for scene in ("776198", "776629", "766638", "750496"):
        for bands in ("rgb", "nir"):
            for grid in ("lr", "hr"):
                assert (
                    BOOK / "assets" / f"overview-{scene}-{bands}-{grid}.webp"
                ).is_file()
    visits = read_data(BOOK / "assets/selection-data.js")
    assert len(visits) == 16
    assert [row["n"] for row in visits if row["selected"]] == [1]
    assert sum(row["quality_pass"] for row in visits) == 2
    data = read_data(BOOK / "outcomes-data.js")
    assert data["n"] == 3928
    for metric in data["metrics"].values():
        groups = metric["groups"]
        assert (
            sum(g["count"] for k, g in groups.items() if k != "all")
            == groups["all"]["count"]
        )
        for group in groups.values():
            for series in ("before", "after"):
                assert sum(group[series]) + group["outside_" + series] == group["count"]


def test_published_retention_curves_match_the_download():
    payload = read_data(BOOK / "quality-retention.js")
    site = read_data(DOCS / "data.js")
    assert site["version"] == "1.1.0"
    assert site["retention"] == payload
    assert payload["defaultMin"] == 0.60
    assert payload["categories"] == {"review": 0, "balanced": 0.60, "tight": 0.80}
    splits = payload["splits"]
    assert [splits["all"][i] for i in (0, 60, 80)] == [3928, 1795, 952]
    assert [splits["train"][i] for i in (0, 60, 80)] == [3109, 1421, 761]
    assert splits["train"][72] == 908
    counts = splits["all"]
    assert site["qualityCategories"] == {
        "review": counts[0] - counts[60],
        "balanced": counts[60] - counts[80],
        "tight": counts[80],
    }
    with (BOOK / "quality-retention.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 505
    for row in rows:
        counts = splits[row["split"]]
        index = round(float(row["threshold"]) * 100)
        assert (
            counts[index] == int(row["kept"]) == int(row["total"]) - int(row["dropped"])
        )
    for i, count in enumerate(splits["all"]):
        assert count == sum(series[i] for key, series in splits.items() if key != "all")
        if i:
            assert count <= splits["all"][i - 1]
