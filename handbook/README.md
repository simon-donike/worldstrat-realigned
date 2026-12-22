# WorldStrat Realigned handbook

Open [the overview](../docs/handbook/index.html) directly in a browser. Its styles, search index, formulas, interactive charts and examples are local. Only external links, including the link back to the image explorer, need a network connection.

For a local preview from the repository root, run

```sh
python3 -m http.server 8800 --bind 127.0.0.1 --directory docs/handbook
```

Open [the local server](http://127.0.0.1:8800/). The server exposes just the handbook.

## Build and host separately

The checked-in static site in `docs/handbook/` works at the root of a domain or under any path. To export it independently, run

```sh
python3 scripts/build_handbook.py --output dist/handbook
```

Serve the contents of that directory as a static site. It has its own entry point, navigation and styles. The build uses the Python standard library and the assets in this repository. No release data, JavaScript package manager or external services are required.

## Edit a chapter

Edit the corresponding `handbook/*.content.html` file. The shared layout is in `layout.html`. The rendering script defines chapter order, introductions, icons and page-specific resources. Use a unique `id` followed by a short `data-nav` label on each section. The builder uses those labels for the section links and local search results. The metrics page also includes `outcomes.content.html`. Write equations in native MathML.

The build copies the project’s two source notebooks into the offline site. The CSS, JavaScript, diagrams and generated data resources live in `docs/handbook/`. Rebuild and check the rendered pages with

```sh
python3 scripts/build_handbook.py
uv run pytest -q tests/test_handbook.py tests/test_publish.py
```

Keep the generated pages and search index alongside the sources. The image explorer in `docs/index.html` links to the handbook.

## Serve the static documentation

The checked-in handbook is already a complete static site. Serve the `docs/` directory from the repository root when you want the explorer and handbook together:

```sh
python3 -m http.server 8800 --bind 127.0.0.1 --directory docs
```

Open `http://127.0.0.1:8800/`. For the handbook alone, use the `docs/handbook/` directory shown above. The public documentation does not require the dataset release, a JavaScript package manager or external services. Use `uv run pytest -q tests/test_handbook.py` to check links, assets and notebook downloads after rebuilding.
