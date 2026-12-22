"""Create the compact, real-scene figures used by the technical handbook."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw, ImageFont

from worldstrat_realigned.cli import DEFAULT_ROOT

OUT = Path("docs/handbook/assets")


def _read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def _stretch(x: np.ndarray) -> np.ndarray:
    x = x.astype("float32")
    lo, hi = np.nanpercentile(x[np.isfinite(x)], [1, 99])
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


def _rgb_lr(arr: np.ndarray) -> np.ndarray:
    return np.moveaxis(_stretch(arr[[3, 2, 1]]), 0, -1)


def _rgb_hr(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    rgb = np.moveaxis(arr[:3].astype("float32") / 10000, 0, -1)
    rgb = cv2.resize(rgb, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return _stretch(rgb)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    root = Path("/usr/share/fonts/truetype/dejavu")
    return ImageFont.truetype(
        root / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size
    )


def _center_crop(image: np.ndarray, target_ratio: float) -> np.ndarray:
    """Center-crop both views to the panel ratio without stretching features."""
    height, width = image.shape[:2]
    source_ratio = width / height
    if source_ratio > target_ratio:
        new_width = int(round(height * target_ratio))
        left = (width - new_width) // 2
        return image[:, left : left + new_width]
    new_height = int(round(width / target_ratio))
    top = (height - new_height) // 2
    return image[top : top + new_height, :]


def _panel(image: np.ndarray, size: tuple[int, int]) -> Image.Image:
    width, height = size
    cropped = _center_crop(image, width / height)
    return Image.fromarray(cropped).resize(size, Image.Resampling.LANCZOS)


def _field_figure(field: np.ndarray) -> Image.Image:
    """Render a square 9 x 9 field with a labeled LR-pixel color scale."""
    magnitude = np.linalg.norm(field, axis=-1)
    maximum = max(float(magnitude.max()), 1e-6)
    encoded = np.uint8(np.clip(magnitude / maximum * 255, 0, 255))
    heat = cv2.cvtColor(
        cv2.applyColorMap(encoded, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB
    )
    heat = Image.fromarray(heat).resize((500, 500), Image.Resampling.NEAREST)
    figure = Image.new("RGB", (700, 590), "#f7f9fc")
    figure.paste(heat, (34, 42))
    draw = ImageDraw.Draw(figure)
    regular, bold = _font(16), _font(18, True)
    draw.text((34, 12), "Local displacement magnitude", fill="#10243e", font=bold)
    draw.text((34, 548), "LR pixels · 9 × 9 control grid", fill="#5b6b7d", font=regular)
    # A vertical bar uses the same OpenCV palette as the heatmap.
    bar_x, bar_y, bar_w, bar_h = 565, 42, 30, 500
    for y in range(bar_h):
        code = np.uint8(round(255 * (1 - y / max(bar_h - 1, 1))))
        color = tuple(
            int(v)
            for v in cv2.cvtColor(
                cv2.applyColorMap(
                    np.array([[code]], dtype=np.uint8), cv2.COLORMAP_TURBO
                ),
                cv2.COLOR_BGR2RGB,
            )[0, 0]
        )
        draw.line((bar_x, bar_y + y, bar_x + bar_w, bar_y + y), fill=color)
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        y = bar_y + bar_h - round(fraction * bar_h)
        draw.line((bar_x + bar_w, y, bar_x + bar_w + 6, y), fill="#10243e", width=1)
        draw.text(
            (bar_x + bar_w + 10, y - 9),
            f"{maximum * fraction:.3f}",
            fill="#5b6b7d",
            font=regular,
        )
    draw.text((bar_x - 2, bar_y + bar_h + 10), "LR px", fill="#5b6b7d", font=regular)
    return figure


def main(release: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(release / "metadata_full.parquet").set_index("id")
    scenes = ["Landcover-778433", "Landcover-750496"]
    canvas = Image.new("RGB", (1400, 760), "#f7f9fc")
    draw = ImageDraw.Draw(canvas)
    title = _font(28, True)
    label = _font(20, True)
    small = _font(17)
    draw.text(
        (42, 24), "Two real pairs, read on the same LR grid", fill="#10243e", font=title
    )
    draw.text(
        (42, 62),
        "The HR view is area-averaged only for this comparison figure.",
        fill="#5b6b7d",
        font=small,
    )
    for i, scene in enumerate(scenes):
        row = rows.loc[scene]
        lr = _read(release / row.lr)
        hr = _read(release / row.hr)
        rgb_lr = (_rgb_lr(lr) * 255).astype("uint8")
        rgb_hr = (_rgb_hr(hr, lr.shape[1:]) * 255).astype("uint8")
        y = 116 + i * 314
        for j, (name, image) in enumerate(
            (("Sentinel-2 · observed", rgb_lr), ("SPOT · corrected target", rgb_hr))
        ):
            x = 42 + j * 660
            thumb = _panel(image, (620, 250))
            canvas.paste(thumb, (x, y))
            draw.rectangle((x, y, x + 620, y + 250), outline="#c9d4df", width=2)
            draw.text(
                (x + 14, y + 14),
                name,
                fill="#ffffff",
                font=label,
                stroke_width=3,
                stroke_fill="#10243e",
            )
        draw.text((42, y + 263), scene, fill="#10243e", font=label)
        draw.text(
            (350, y + 267),
            f"registration {row.registration_method} · residual {row.residual_median_lr:.3f} LR px · SAM {row.sam_deg:.3f}°",
            fill="#5b6b7d",
            font=small,
        )
    canvas.save(output / "lab-pairs.webp", quality=92, method=6)

    # A small local-error map from the saved 9 × 9 inverse field, when present.
    row = rows.loc["Landcover-783591"]
    field = np.asarray(row.inverse_field_lr, dtype="float32").reshape(9, 9, 2)
    _field_figure(field).save(output / "lab-local-field.webp", quality=92, method=6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=DEFAULT_ROOT / "release")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.release, args.output)
