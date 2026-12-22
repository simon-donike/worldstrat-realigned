"""Render the README comparisons from release rasters, with no synthetic detail.

Run with `uv run python tools/preview/readme_figures.py --release PATH` from the
repository root. The source cache supplies raw SPOT.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from worldstrat_realigned.cli import DEFAULT_ROOT
from worldstrat_realigned.manifest import full_path
from worldstrat_realigned.registration import warp
from worldstrat_realigned.worldcover import CLASSES
from webassets import (
    COVER_COLORS,
    cover_image,
    _jsonable,
    _matrix,
    _raw_hr,
    _read,
    _gray,
    _stretch,
)

OUT = Path("docs/handbook/figures")
RELEASE = DEFAULT_ROOT / "release"
DARK = "#152019"
PAPER = "#f7f6f0"
ORANGE = "#ff5520"


def font(size, variant=""):
    path = Path(get_data_path()) / "fonts/ttf" / f"DejaVuSans{variant}.ttf"
    return ImageFont.truetype(str(path), size)


def raster(rgb):
    return Image.fromarray((rgb * 255 + 0.5).astype("uint8"))


def heading(draw, x, y, label, val, width):
    draw.rectangle((x, y - 5, x + 10, y + 5), fill=ORANGE)
    draw.text((x + 25, y), label, font=font(23, "-Bold"), anchor="lm", fill=PAPER)
    draw.text((x + width, y), val, font=font(21, "Mono"), anchor="rm", fill=PAPER)


def save_loop(name, frames, times):
    frames[0].save(
        OUT / name,
        save_all=True,
        append_images=frames[1:],
        duration=times,
        loop=0,
        disposal=1,
        optimize=False,
    )


def reveal(row):
    """Quantize once, then vary just the divider and the strip it uncovers."""
    release = RELEASE
    hr = _read(release / row.hr)[:3] / 10000
    lr = _read(release / row.lr)[[3, 2, 1]]
    lr = np.stack(
        [cv2.resize(b, hr.shape[:0:-1], interpolation=cv2.INTER_CUBIC) for b in lr]
    )
    crop = np.s_[:, 241:787, 27:1027]
    lo, hi = np.percentile([lr[crop], hr[crop]], [0.6, 99.8])
    panels = []
    for data in (lr, hr):
        panel = Image.new("RGB", (1000, 616), DARK)
        panel.paste(raster(_stretch(data[crop], lo, hi)), (0, 70))
        draw = ImageDraw.Draw(panel)
        heading(draw, 24, 34, "Sentinel-2", "10 m", 450)
        heading(draw, 526, 34, "Aligned SPOT", "1.5 m", 450)
        draw.line((500, 18, 500, 52), "#67716a", 1)
        panels.append(panel)
    combined = Image.new("RGB", (1000, 1232))
    for i, panel in enumerate(panels):
        combined.paste(panel, (0, i * 616))
    palette = combined.quantize(252)
    palette.putpalette(palette.getpalette()[:756] + [255, 85, 32, 255, 255, 255])
    left, right = [
        p.quantize(palette=palette, dither=Image.Dither.NONE) for p in panels
    ]
    frames, times = [], []
    for i in range(120):
        x = round(500 + 442 * np.sin(i * np.pi / 60))
        frame = right.copy()
        frame.paste(left.crop((0, 70, x, 616)), (0, 70))
        draw = ImageDraw.Draw(frame)
        draw.line((x, 70, x, 616), 253, 3)
        draw.ellipse((x - 26, 317, x + 26, 369), fill=252)
        for side in (-1, 1):
            draw.line(
                [(x + side * 6, 335), (x + side * 14, 343), (x + side * 6, 351)], 253, 3
            )
        frames.append(frame)
        times.append(850 if i in (30, 90) else 40)
    frames[0].convert("RGB").save(OUT / "pair.webp", quality=94, method=6)
    save_loop("reveal.gif", frames, times)


def blink(row):
    """Alternate both real SPOT crops with the very same Sentinel-2 reference."""
    release = RELEASE
    observed = _read(release / row.lr)[[3, 2, 1]]
    raw = _raw_hr(DEFAULT_ROOT, row.name).astype("float32")[:3] / 10000
    aligned = _read(release / row.hr).astype("float32")[:3] / row.hr_scale

    def average(data):
        return np.stack(
            [
                cv2.resize(band, observed.shape[:0:-1], interpolation=cv2.INTER_AREA)
                for band in data
            ]
        )

    # All three views use the same LR pixel boundaries and display transfer.
    # Only the stored target includes the pipeline's warp and calibration.
    crop = np.s_[:, 23:63, 16:76]
    crops = [a[crop] for a in (average(raw), observed, average(aligned))]
    zoom = 11
    bounds = np.s_[23 * zoom : 63 * zoom, 16 * zoom : 76 * zoom]
    detail = [
        cv2.resize(
            np.moveaxis(a, 0, -1),
            (observed.shape[2] * zoom, observed.shape[1] * zoom),
            interpolation=cv2.INTER_CUBIC,
        )[bounds]
        for a in (raw, aligned)
    ]
    lo, hi = np.percentile(detail, [0.4, 99.8])
    size = (660, 440)
    original, reference, corrected = [
        raster(_stretch(a, lo, hi)).resize(size, Image.Resampling.BICUBIC)
        for a in crops
    ]
    frames = []
    sharp = [raster(_stretch(np.moveaxis(a, -1, 0), lo, hi)) for a in detail]
    for caption, left, right in (
        ("SPOT  /  Full detail", *sharp),
        ("Sentinel-2  /  Reference", reference, reference),
        ("SPOT  /  10 m average", original, corrected),
    ):
        sheet = Image.new("RGB", (1324, 580), DARK)
        draw = ImageDraw.Draw(sheet)
        for x, label, residual, panel in (
            (0, "Unaligned", row.residual_initial_lr, left),
            (664, "Aligned", row.residual_median_lr, right),
        ):
            heading(draw, x + 24, 34, label, f"{residual:.3f} LR px", 612)
            sheet.paste(panel, (x, 70))
            # Stationary sight marks just outside the dark field's NW corner
            # in the observed crop, identical across panels and frames.
            for dx, dy in ((0, -1), (-1, 0)):
                tick = [(x + 398 + dx * t, 220 + dy * t) for t in (12, 49)]
                draw.line(tick, DARK, width=5)
                draw.line(tick, PAPER, width=2)
        draw.text((24, 545), row.name, font=font(22, "Mono"), fill=PAPER, anchor="lm")
        draw.text(
            (1300, 545),
            caption,
            font=font(24, "-Bold"),
            fill=PAPER if left is reference else "#ff9566",
            anchor="rm",
        )
        frames.append(sheet)
    # No interpolation between observations. A joint palette prevents flicker
    # from independent color quantization of the three states.
    joint = Image.new("RGB", (1324, 580 * len(frames)))
    for i, frame in enumerate(frames):
        joint.paste(frame, (0, i * 580))
    palette = joint.quantize(256)
    save_loop(
        "alignment.gif",
        [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames],
        [1400, 1100, 1100],
    )
    frames[0].save(OUT / "alignment.webp", quality=96, method=6)


def contours(row):
    """Blink the exact same measured Sentinel-2 contours on both SPOT crops."""
    raw = _raw_hr(DEFAULT_ROOT, row.name).astype("float32") / 10000
    lr = _read(RELEASE / row.lr)[[3, 2, 1, 7]]
    rec = _jsonable(dict(row))
    aligned, valid = warp(
        raw,
        np.any(raw != 0, axis=0),
        _matrix(rec),
        lr.shape[1:],
        rec.get("inverse_field_lr"),
    )
    aligned[:, ~valid] = 0
    # Detect edges on the enlarged LR observation once, independently of SPOT.
    lrgray = cv2.resize(_gray(lr), raw.shape[:0:-1], interpolation=cv2.INTER_CUBIC)
    gray8 = (_stretch(np.stack([lrgray] * 3))[:, :, 0] * 255).astype("uint8")
    crop = np.s_[388:602, 145:425]
    edges = cv2.Canny(gray8, 45, 115)[crop]
    width = 560
    plain = Image.new("RGB", (2 * width + 4, 498), DARK)
    draw = ImageDraw.Draw(plain)
    masks = Image.new("L", plain.size)
    lo, hi = np.percentile(_gray(raw), [0.8, 99.6])
    for i, (data, label, score) in enumerate(
        [
            (raw, "Original", row.residual_initial_lr),
            (aligned, "Registered", row.residual_median_lr),
        ]
    ):
        x = i * (width + 4)
        heading(draw, x + 22, 34, label, f"{score:.3f} LR px", width - 44)
        gray = _gray(data)[crop]
        rgb = raster(_stretch(np.stack([gray] * 3), lo, hi))
        plain.paste(rgb.resize((width, 428), Image.Resampling.BICUBIC), (x, 70))
        masks.paste(
            Image.fromarray(edges).resize((width, 428), Image.Resampling.BICUBIC),
            (x, 70),
        )
    sheet = Image.composite(Image.new("RGB", plain.size, ORANGE), plain, masks)
    sheet.save(OUT / "registration.webp", quality=94, method=6)
    # Share a palette so the stationary background stays stable as the lines fade.
    palette = sheet.quantize(256)
    frames = [
        Image.blend(plain, sheet, v).quantize(palette=palette, dither=Image.Dither.NONE)
        for v in (1, 0.7, 0.3, 0, 0.3, 0.7)
    ]
    save_loop("edges.gif", frames, [2000, 80, 80, 1200, 80, 80])


def gallery(table):
    """Plot calibrated RGB and NIR/red/green composites at the same locations."""
    sheet = Image.new("RGB", (1568, 928), DARK)
    draw = ImageDraw.Draw(sheet)
    for i, tile in enumerate(("770179", "750496", "975316")):
        row = table.loc[f"Landcover-{tile}"]
        data = _read(RELEASE / row.hr).astype("float32") / 10000
        x = i * 524
        draw.text(
            (x + 260, 34), row.name, font=font(26, "Mono"), fill=PAPER, anchor="mm"
        )
        for j, bands in enumerate(([0, 1, 2], [3, 0, 1])):
            rgb = data[bands, 30:-30, 30:-30]
            lo, hi = np.percentile(rgb, [0.8, 99.8])
            rendered = cv2.resize(
                _stretch(rgb, lo, hi), (520, 520), interpolation=cv2.INTER_AREA
            )
            sheet.paste(raster(rendered[46:474]), (x, 68 + j * 432))
    sheet.save(OUT / "bands.webp", quality=94, method=6)


def manifest(row):
    """Show the actual WorldCover grid and pair diagnostics for one scene."""
    release = RELEASE
    hr = _read(release / row.hr)[:3].astype("float32") / row.hr_scale
    classes = _read(release / row.worldcover)[0]
    lo, hi = np.percentile(hr[:, 40:-40, 40:-40], [0.8, 99.8])
    rgb = raster(_stretch(hr, lo, hi))
    sheet = Image.new("RGB", (1500, 710), DARK)
    draw = ImageDraw.Draw(sheet)

    def label(x, y, name, size=25, style="", color=PAPER, anchor="lm"):
        draw.text((x, y), name, font=font(size, style), fill=color, anchor=anchor)

    label(32, 46, row.name, 34, "-Bold")
    label(
        1466,
        46,
        f'{row.split.upper()}   /   VISIT {row.n:02d} OF 16   /   {str(getattr(row, "quality_category", "review")).upper()}',
        24,
        "Mono",
        "#f89b6d",
        "rm",
    )
    for x, name, panel, filtering in (
        (32, "Aligned SPOT  /  RGB", rgb, Image.Resampling.LANCZOS),
        (
            492,
            "ESA WorldCover  /  2021",
            cover_image(classes),
            Image.Resampling.NEAREST,
        ),
    ):
        sheet.paste(panel.resize((450, 450), filtering), (x, 90))
        label(x, 568, name, 23, "Mono")
    label(990, 115, "Land cover", 32, "-Bold")
    shares = json.loads(row.worldcover_percentages_json)
    entries = sorted(
        [(int(k), v) for k, v in shares.items() if v], key=lambda item: -item[1]
    )
    start = 990
    for i, (code, share) in enumerate(entries):
        color = COVER_COLORS[code]
        end = start + share * 4.76
        draw.rectangle((round(start), 165, round(end), 187), fill=color)
        start = end
        y = 239 + i * 60
        draw.rectangle((990, y - 10, 1010, y + 10), fill=color)
        label(1028, y, CLASSES[code], 24)
        label(1466, y, f"{share:.2f}%", 24, "Mono", anchor="rm")
    label(
        990, 568, f"{row.worldcover_valid_fraction:.0%} of the grid mapped", 23, "Mono"
    )
    draw.line((32, 609, 1468, 609), "#626c60", 2)
    for x, name, value in [
        (32, "Quality score", f"{row.quality_score:.3f}"),
        (404, "Clear overlap", f"{row.clear_fraction:.1%}"),
        (778, "Residual", f"{row.residual_median_lr:.3f} px"),
        (1160, "Angle", f"{row.sam_deg:.2f}°"),
    ]:
        label(x, 658, name, 24)
        label(
            x + int(draw.textlength(name, font=font(24))) + 16,
            658,
            value,
            31,
            "-Bold",
            "#ff9566",
        )
    sheet.save(OUT / "manifest.webp", quality=96, method=6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release",
        type=Path,
        default=RELEASE,
        help="Published release directory (defaults to WORLDSTRAT_ROOT/release)",
    )
    args = parser.parse_args()
    RELEASE = args.release.expanduser().resolve()
    OUT.mkdir(exist_ok=True)
    table = pd.read_parquet(full_path(RELEASE)).set_index("id")
    reveal(table.loc["Landcover-730059"])
    blink(table.loc["Landcover-936484"])
    contours(table.loc["Landcover-778433"])
    gallery(table)
    manifest(table.loc["Landcover-750496"])
