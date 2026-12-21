"""Reader for the materialised WorldStrat-SISR release.

The release deliberately keeps the native dimensions of each scene.  A pair
therefore has an LR stack (usually 157x159) and an HR stack (usually
1054x1054), rather than a padded global tensor.  Crops are mapped by pixel
edges and do not resample either observation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


def _path(root: Path, value: Any) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else root / p


def _read(path: Path, window: Window | None = None) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(window=window)


def _shape(path: Path) -> tuple[int, int]:
    with rasterio.open(path) as src:
        return src.height, src.width


def _edge_window(
    lr_window: tuple[int, int, int, int],
    lr_shape: tuple[int, int],
    hr_shape: tuple[int, int],
) -> Window:
    """Map an LR ``(row, col, height, width)`` crop through pixel edges."""

    row, col, height, width = (int(x) for x in lr_window)
    lh, lw = lr_shape
    hh, hw = hr_shape
    r0 = int(round(row * hh / lh))
    r1 = int(round((row + height) * hh / lh))
    c0 = int(round(col * hw / lw))
    c1 = int(round((col + width) * hw / lw))
    r0, c0 = max(0, r0), max(0, c0)
    r1, c1 = min(hh, max(r0 + 1, r1)), min(hw, max(c0 + 1, c1))
    return Window(c0, r0, c1 - c0, r1 - r0)


def _coerce_record(record: Mapping[str, Any] | pd.Series) -> dict[str, Any]:
    return dict(record)


def read_pair(
    root: str | Path,
    record: Mapping[str, Any] | pd.Series,
    window: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Read one pair as NumPy arrays.

    ``window`` is an LR pixel-edge tuple ``(row, col, height, width)``.  The
    corresponding HR window is computed independently from the two raster
    shapes, preserving the non-integer scale ratio.
    """

    root_path = Path(root)
    rec = _coerce_record(record)
    lr_path = _path(root_path, rec["lr"])
    hr_path = _path(root_path, rec["hr"])
    qa_path = (
        _path(root_path, rec["qa"]) if rec.get("qa") not in (None, "", "nan") else None
    )
    hr_valid_path = (
        _path(root_path, rec["hr_valid"])
        if rec.get("hr_valid") not in (None, "", "nan")
        else None
    )

    lr_h, lr_w = _shape(lr_path)
    hr_h, hr_w = _shape(hr_path)
    lr_win = Window(0, 0, lr_w, lr_h)
    hr_win = Window(0, 0, hr_w, hr_h)
    if window is not None:
        row, col, height, width = (int(x) for x in window)
        if (
            row < 0
            or col < 0
            or height <= 0
            or width <= 0
            or row + height > lr_h
            or col + width > lr_w
        ):
            raise ValueError(f"LR crop {window} is outside {(lr_h, lr_w)}")
        lr_win = Window(col, row, width, height)
        hr_win = _edge_window(window, (lr_h, lr_w), (hr_h, hr_w))

    lr = _read(lr_path, lr_win).astype(np.float32, copy=False)
    hr = _read(hr_path, hr_win)
    if np.issubdtype(hr.dtype, np.integer):
        hr = hr.astype(np.float32) / float(rec.get("hr_scale", 10000))
    if qa_path is None:
        raise ValueError("Missing QA path")
    qa = _read(qa_path, lr_win)[0].astype(np.uint8, copy=False)
    with rasterio.open(hr_path) as ds:
        hr_valid = ds.dataset_mask(window=hr_win) > 0
    if hr_valid_path is not None:
        hr_valid &= _read(hr_valid_path, hr_win)[0].astype(bool)
    # The internal mask preserves sub-LR-pixel edges in the stored HR.
    return {
        "id": str(rec.get("id", rec.get("tile", ""))),
        "lr": lr,
        "hr": hr,
        "qa": qa,
        "hr_valid": hr_valid,
    }


class WorldStratSISR:
    """Index and load the one-LR-per-HR WorldStrat-SISR release."""

    def __init__(
        self,
        root: str | Path,
        split: str | None = None,
        quality_only: bool = False,
        crop_size_lr: int | tuple[int, int] | None = None,
        seed: int = 0,
    ) -> None:
        self.root = Path(root)
        for name in ("metadata.parquet", "metadata.csv", "metadata.jsonl"):
            candidate = self.root / name
            if candidate.exists():
                if candidate.suffix == ".parquet":
                    table = pd.read_parquet(candidate)
                elif candidate.suffix == ".jsonl":
                    table = pd.read_json(candidate, lines=True)
                else:
                    table = pd.read_csv(candidate)
                break
        else:
            raise FileNotFoundError(f"No metadata.parquet/csv/jsonl under {self.root}")
        if split is not None and "split" in table:
            table = table[table["split"].fillna("unassigned").astype(str) == split]
        if quality_only and "quality_pass" in table:
            value = (
                table["quality_pass"].astype(str).str.lower().isin(("true", "1", "yes"))
            )
            table = table[value]
        self.metadata = table.reset_index(drop=True)
        self.crop_size_lr = crop_size_lr
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.metadata)

    def _crop(self, rec: Mapping[str, Any]) -> tuple[int, int, int, int] | None:
        if self.crop_size_lr is None:
            return None
        size = (
            (self.crop_size_lr, self.crop_size_lr)
            if isinstance(self.crop_size_lr, int)
            else self.crop_size_lr
        )
        h, w = _shape(_path(self.root, rec["lr"]))
        ch, cw = map(int, size)
        if ch <= 0 or cw <= 0 or ch > h or cw > w:
            raise ValueError(f"crop_size_lr {(ch, cw)} exceeds LR shape {(h, w)}")
        return (
            int(self.rng.integers(0, h - ch + 1)),
            int(self.rng.integers(0, w - cw + 1)),
            ch,
            cw,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.metadata.iloc[int(index)]
        sample = read_pair(self.root, rec, self._crop(rec))
        # Torch is intentionally imported here, so metadata inspection and
        # NumPy-only preprocessing do not require a torch installation.
        try:
            import torch
        except (
            ImportError
        ) as exc:  # pragma: no cover - exercised by users without torch
            raise ImportError("WorldStratSISR.__getitem__ requires torch") from exc
        sample["lr"] = torch.from_numpy(np.ascontiguousarray(sample["lr"]))
        sample["hr"] = torch.from_numpy(np.ascontiguousarray(sample["hr"]))
        sample["qa"] = torch.from_numpy(np.ascontiguousarray(sample["qa"]))
        sample["hr_valid"] = torch.from_numpy(np.ascontiguousarray(sample["hr_valid"]))
        return sample
