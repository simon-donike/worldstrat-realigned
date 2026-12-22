"""Native-grid reads and fixed-size super-resolution batches for WorldStrat Realigned."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from .quality import CATEGORY_MINIMUMS, DEFAULT_MIN_QUALITY

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

Size = int | tuple[int, int]
CropMode = Literal["random", "center"]


def _size(value: Size, name: str) -> tuple[int, int]:
    dims = value if isinstance(value, (tuple, list)) else (value, value)
    if len(dims) != 2 or any(
        isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x <= 0
        for x in dims
    ):
        raise ValueError(f"{name} must be a positive integer or a (height, width) pair")
    return int(dims[0]), int(dims[1])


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


def _valid_mask(
    src: rasterio.DatasetReader, path: Path | None, window: Window
) -> np.ndarray:
    valid = src.dataset_mask(window=window) > 0
    if path is not None:
        valid &= _read(path, window)[0].astype(bool)
    return valid


def _support(
    offset: int, length: int, lr: int, hr: int, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Native HR pixels touched by each output pixel, as half-open intervals."""
    # Integer floor/ceil avoids including a neighbor at an exact pixel boundary.
    edges = (offset * count + np.arange(count + 1, dtype=np.int64) * length) * hr
    unit = count * lr
    return edges[:-1] // unit, (edges[1:] + unit - 1) // unit


def _fixed_target(
    src: rasterio.DatasetReader,
    mask_path: Path | None,
    lr_win: Window,
    lr_shape: tuple[int, int],
    size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Area-average the exact LR footprint and require full valid support."""
    lh, lw = lr_shape
    h, w = size
    win = Window(
        lr_win.col_off * src.width / lw,
        lr_win.row_off * src.height / lh,
        lr_win.width * src.width / lw,
        lr_win.height * src.height / lh,
    )
    hr = src.read(
        window=win, out_shape=(src.count, h, w), resampling=Resampling.average
    )
    top, bottom = _support(lr_win.row_off, lr_win.height, lh, src.height, h)
    left, right = _support(lr_win.col_off, lr_win.width, lw, src.width, w)
    y, x = int(top[0]), int(left[0])
    cover = Window(x, y, int(right[-1]) - x, int(bottom[-1]) - y)
    valid = _valid_mask(src, mask_path, cover)
    if valid.all():
        return hr, np.ones(size, dtype=bool)

    # Count invalid contributors using a summed-area table. Averaging a byte
    # mask can round small missing fractions away, especially at scene edges.
    bad = np.pad(~valid, ((1, 0), (1, 0))).cumsum(0, dtype=np.int32)
    bad.cumsum(axis=1, out=bad, dtype=np.int32)
    top, bottom = top[:, None] - y, bottom[:, None] - y
    left, right = left - x, right - x
    missing = bad[bottom, right] - bad[bottom, left] - bad[top, right] + bad[top, left]
    hr[:, missing > 0] = 0
    return hr, missing == 0


def read_pair(
    root: str | Path,
    record: Mapping[str, Any] | pd.Series,
    window: tuple[int, int, int, int] | None = None,
    *,
    crop_size_hr: Size | None = None,
) -> dict[str, Any]:
    """Read one pair as NumPy arrays.

    ``window`` is (row, column, height, width) on the LR grid, defaulting to
    the whole scene. Omit ``crop_size_hr`` for native SPOT pixels with rounded
    crop edges. Supply an integer or (height, width) to area-average SPOT
    over the same footprint. Fixed-size pixels with incomplete support are
    zero and have ``hr_valid=False``. LR, QA and WorldCover stay on the LR grid.
    """

    root_path = Path(root)
    rec = dict(record)
    lr_path = _path(root_path, rec["lr"])
    hr_path = _path(root_path, rec["hr"])
    qa_path = (
        _path(root_path, rec["qa"]) if rec.get("qa") not in (None, "", "nan") else None
    )
    hr_valid_path = (
        _path(root_path, rec["hr_valid"])
        if pd.notna(rec.get("hr_valid")) and rec["hr_valid"] not in ("", "nan")
        else None
    )

    with rasterio.open(lr_path) as src:
        lr_h, lr_w = src.shape
        if window is None:
            window = (0, 0, lr_h, lr_w)
        row, col, height, width = map(int, window)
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
        lr = src.read(window=lr_win, out_dtype="float32")

    # Precomputed overviews have their own rounded edges and mask support.
    with rasterio.open(hr_path, overview_level="NONE") as src:
        if crop_size_hr is None:
            hr_win = _edge_window(window, (lr_h, lr_w), src.shape)
            hr = src.read(window=hr_win)
            hr_valid = _valid_mask(src, hr_valid_path, hr_win)
        else:
            hr, hr_valid = _fixed_target(
                src,
                hr_valid_path,
                lr_win,
                (lr_h, lr_w),
                _size(crop_size_hr, "crop_size_hr"),
            )
    if np.issubdtype(hr.dtype, np.integer):
        hr = hr.astype(np.float32) / float(rec.get("hr_scale", 10000))
    if qa_path is None:
        raise ValueError("Missing QA path")
    qa = _read(qa_path, lr_win)[0].astype(np.uint8, copy=False)
    sample = {
        "id": str(rec.get("id", rec.get("tile", ""))),
        "lr": lr,
        "hr": hr,
        "qa": qa,
        "hr_valid": hr_valid,
    }
    if pd.notna(rec.get("worldcover")) and rec["worldcover"]:
        sample["worldcover"] = _read(_path(root_path, rec["worldcover"]), lr_win)[0]
    return sample


def _augment(sample: dict[str, Any], rng: np.random.Generator) -> None:
    """Apply one orientation to both images and every spatial mask."""
    square = all(sample[k].shape[-2] == sample[k].shape[-1] for k in ("lr", "hr"))
    turns = int(rng.integers(4)) if square else 2 * int(rng.integers(2))
    flip_x, flip_y = rng.random(2) < 0.5
    for key, array in sample.items():
        if isinstance(array, np.ndarray):
            if flip_x:
                array = np.flip(array, axis=-1)
            if flip_y:
                array = np.flip(array, axis=-2)
            sample[key] = np.rot90(array, turns, axes=(-2, -1))


def _quality_subset(
    table: pd.DataFrame, minimum: float | str | None, category: str | None
) -> pd.DataFrame:
    """Apply one inclusive floor or a single non-overlapping score band."""
    if "quality_score" not in table:
        raise ValueError(
            "quality filtering requires a quality_score column in the manifest"
        )
    if category is not None and not isinstance(category, str):
        raise TypeError("quality_category must be a category name")
    floor = category if category is not None else minimum
    if isinstance(floor, str):
        if floor not in CATEGORY_MINIMUMS:
            names = ", ".join(CATEGORY_MINIMUMS)
            raise ValueError(f"unknown quality category {floor!r}. Choose {names}")
        floor = CATEGORY_MINIMUMS[floor]
    if isinstance(floor, bool) or floor is None:
        raise TypeError("min_quality must be a number between 0 and 1")
    floor = float(floor)
    if not 0 <= floor <= 1:
        raise ValueError("min_quality must be between 0 and 1")
    score = pd.to_numeric(table["quality_score"], errors="coerce")
    keep = score.ge(floor)
    if category is not None:
        upper = min(
            (value for value in CATEGORY_MINIMUMS.values() if value > floor),
            default=None,
        )
        if upper is not None:
            keep &= score.lt(upper)
    return table[keep].reset_index(drop=True)


def _benchmark_subset(table: pd.DataFrame, split: str | None) -> pd.DataFrame:
    """Apply the conservative v1.1 benchmark protocol.

    The protocol deliberately fails closed when the overlap flag is absent or
    contains an unknown value.  This prevents an old or hand-edited manifest
    from silently entering an evaluation split that was intended to be
    spatially disjoint.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError("benchmark=True requires split='train', 'val' or 'test'")
    missing = [
        name
        for name in ("quality_category", "quality_score", "cross_split_overlap")
        if name not in table
    ]
    if missing:
        raise ValueError(
            "benchmark protocol requires manifest columns " + ", ".join(missing)
        )
    overlap = table["cross_split_overlap"]
    known = overlap.map(lambda value: isinstance(value, (bool, np.bool_)))
    if not bool(known.all()):
        raise ValueError(
            "benchmark protocol requires cross_split_overlap to be true or false "
            "for every manifest row"
        )
    score = pd.to_numeric(table["quality_score"], errors="coerce")
    if bool(score.isna().any()) or bool((~score.between(0.0, 1.0)).any()):
        raise ValueError(
            "benchmark protocol requires finite quality_score values in [0, 1]"
        )
    keep = table["split"].eq(split) & score.ge(DEFAULT_MIN_QUALITY) & overlap.eq(False)
    return table[keep].reset_index(drop=True)


class WorldStratRealigned:
    """Map-style PyTorch dataset with optional paired crops and augmentation.

    By default this dataset exposes all pairs. Set ``min_quality`` to an
    inclusive numeric floor or to "review", "balanced" or "tight". Use
    ``quality_category`` to select one band only. The older ``quality_only=True``
    selector still uses the separate no-flags diagnostic.

    Set both crop sizes for stackable batches, e.g. ``crop_size_lr=128`` and
    ``crop_size_hr=512``. An integer denotes a square. Tuples use (height, width).
    LR-only crops retain native HR sampling, so target shapes can vary. With
    neither size, return full scenes. Random crops are drawn on each access.
    Set ``crop_mode="center"`` and leave ``augment=False`` for repeatable crops.
    Set ``benchmark=True`` to apply the conservative v1.1 benchmark protocol.
    It requires a known ``train``, ``val`` or ``test`` split, a score of at
    least 0.60 and ``cross_split_overlap=False``. The flag is opt-in and cannot
    be combined with another quality selector.
    """

    def __init__(
        self,
        root: str | Path,
        split: str | None = None,
        quality_only: bool | None = None,
        crop_size_lr: Size | None = None,
        seed: int = 0,
        *,
        crop_size_hr: Size | None = None,
        crop_mode: CropMode = "random",
        augment: bool = False,
        min_quality: float | str | None = None,
        quality_category: str | None = None,
        benchmark: bool = False,
    ) -> None:
        if crop_mode not in ("random", "center"):
            raise ValueError("crop_mode must be 'random' or 'center'")
        if crop_size_hr is not None and crop_size_lr is None:
            raise ValueError("crop_size_hr requires crop_size_lr for paired crops")
        if quality_only not in (None, True, False):
            raise TypeError("quality_only must be True, False or None")
        if not isinstance(benchmark, bool):
            raise TypeError("benchmark must be True or False")
        if benchmark and (
            quality_only is not None
            or min_quality is not None
            or quality_category is not None
        ):
            raise ValueError(
                "benchmark cannot be combined with quality_only, min_quality or "
                "quality_category"
            )
        if min_quality is not None and quality_category is not None:
            raise ValueError("min_quality and quality_category are mutually exclusive")
        if quality_only is not None and (
            min_quality is not None or quality_category is not None
        ):
            raise ValueError(
                "quality_only cannot be combined with min_quality or quality_category"
            )
        self.crop_size_lr = (
            _size(crop_size_lr, "crop_size_lr") if crop_size_lr is not None else None
        )
        self.crop_size_hr = (
            _size(crop_size_hr, "crop_size_hr") if crop_size_hr is not None else None
        )
        self.crop_mode = crop_mode
        self.augment = augment
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._worker_seed = None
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
        if "split" not in table:
            table["split"] = "unknown"
        table["split"] = (
            table["split"]
            .fillna("unknown")
            .replace({"unassigned": "unknown", "": "unknown"})
        )
        if benchmark:
            table = _benchmark_subset(table, split)
            split = None
        if split is not None:
            table = table[table["split"] == split]
        if quality_only is True and "quality_pass" in table:
            value = (
                table["quality_pass"].astype(str).str.lower().isin(("true", "1", "yes"))
            )
            table = table[value]
        elif quality_only is True:
            raise ValueError("quality_only=True requires a quality_pass column")
        elif min_quality is not None or quality_category is not None:
            table = _quality_subset(table, min_quality, quality_category)
        self.metadata = table.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.metadata)

    def _crop(self, rec: Mapping[str, Any]) -> tuple[int, int, int, int] | None:
        if self.crop_size_lr is None:
            return None
        if pd.notna(rec.get("lr_height")) and pd.notna(rec.get("lr_width")):
            h, w = int(rec["lr_height"]), int(rec["lr_width"])
        else:
            h, w = _shape(_path(self.root, rec["lr"]))
        ch, cw = self.crop_size_lr
        if ch > h or cw > w:
            raise ValueError(
                f"crop_size_lr {(ch, cw)} exceeds LR shape {(h, w)} for {rec.get('id', rec['lr'])}"
            )
        if self.crop_mode == "center":
            return (h - ch) // 2, (w - cw) // 2, ch, cw
        return (
            int(self.rng.integers(0, h - ch + 1)),
            int(self.rng.integers(0, w - cw + 1)),
            ch,
            cw,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        # Torch is intentionally imported here, so metadata inspection and
        # NumPy-only preprocessing do not require a torch installation.
        try:
            import torch
        except (
            ImportError
        ) as exc:  # pragma: no cover - exercised by users without torch
            raise ImportError("WorldStratRealigned.__getitem__ requires torch") from exc
        # A forked or pickled dataset otherwise repeats the parent's RNG in
        # every worker. PyTorch supplies a fresh seed for each new worker.
        worker = torch.utils.data.get_worker_info()
        if worker is not None and worker.seed != self._worker_seed:
            self.rng = np.random.default_rng([self.seed, worker.seed])
            self._worker_seed = worker.seed
        rec = self.metadata.iloc[int(index)]
        sample = read_pair(
            self.root, rec, self._crop(rec), crop_size_hr=self.crop_size_hr
        )
        if self.augment:
            _augment(sample, self.rng)
        for key, value in sample.items():
            if isinstance(value, np.ndarray):
                # Flipped singleton axes may have negative strides even when
                # NumPy reports the array as contiguous.
                if any(step < 0 for step in value.strides):
                    value = value.copy()
                sample[key] = torch.from_numpy(np.ascontiguousarray(value))
        return sample


def make_dataloader(
    root: str | Path,
    *,
    split: str,
    crop_size_lr: Size,
    crop_size_hr: Size,
    batch_size: int = 1,
    quality_only: bool | None = None,
    augment: bool = False,
    crop_mode: CropMode | None = None,
    shuffle: bool | None = None,
    seed: int = 0,
    num_workers: int = 0,
    min_quality: float | str | None = None,
    quality_category: str | None = None,
    benchmark: bool = False,
    **loader_kwargs: Any,
) -> DataLoader:
    """Build a seeded PyTorch DataLoader for one split and two fixed sizes.

    On v1.1 manifests the default minimum is Balanced (0.60) on every
    split. Set ``min_quality=0`` for all pairs or ``quality_category`` for one
    disjoint band. Set ``benchmark=True`` for the conservative evaluation
    protocol, which additionally excludes unknown splits and flagged spatial
    overlap. Legacy manifests keep the original unfiltered default.

    Training defaults to shuffled random crops. Other splits use ordered
    center crops. Augmentation is opt-in. Extra keywords such as ``drop_last``
    and ``pin_memory`` are forwarded to PyTorch's DataLoader.
    """
    import torch

    training = split == "train"
    if crop_mode is None:
        crop_mode = "random" if training else "center"
    if crop_size_lr is None or crop_size_hr is None:
        raise ValueError(
            "Fixed-size batches require both crop_size_lr and crop_size_hr"
        )
    dataset = WorldStratRealigned(
        root,
        split=split,
        quality_only=quality_only,
        crop_size_lr=crop_size_lr,
        crop_size_hr=crop_size_hr,
        seed=seed,
        crop_mode=crop_mode,
        augment=augment,
        min_quality=min_quality,
        quality_category=quality_category,
        benchmark=benchmark,
    )
    # v1.0 also had a score, with a different scale and no categories.
    if (
        not benchmark
        and quality_only is None
        and min_quality is None
        and quality_category is None
        and "quality_category" in dataset.metadata
    ):
        dataset.metadata = _quality_subset(dataset.metadata, DEFAULT_MIN_QUALITY, None)
    if shuffle is None:
        # A custom sampler controls ordering. RandomSampler also requires a
        # nonempty split, which small pilots need not have after filtering.
        shuffle = (
            training
            and len(dataset) > 0
            and all(
                loader_kwargs.get(key) is None for key in ("sampler", "batch_sampler")
            )
        )
    loader_kwargs.setdefault("generator", torch.Generator().manual_seed(seed))
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        **loader_kwargs,
    )
