# WorldStrat Realigned handbook

WorldStrat Realigned is an independent derivative of [WorldStrat v1.1](https://worldstrat.github.io/).

Open [the overview](../docs/handbook/index.html) in a browser. For a local
preview from the repository root, run

```sh
python3 -m http.server 8800 --bind 127.0.0.1 --directory docs/handbook
```

Edit `handbook/*.content.html`. The shared layout and navigation live in
`layout.html`. The checked-in `docs/handbook/` site is static. Serve `docs/`
to open the image explorer and handbook together.

The explorer and handbook share colors and wordmark styles in
`docs/handbook/brand.css`. Edit the globe in `docs/mark.svg` and rebuild
to refresh the standalone copy.

Rebuild and check the handbook with

```sh
python3 scripts/build_handbook.py
uv run pytest -q tests/test_handbook.py tests/test_publish.py
```

The builder needs only Python and the checked-in assets.
