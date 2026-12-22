from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from worldstrat_realigned.dataset import WorldStratRealigned, make_dataloader, read_pair
from worldstrat_realigned.quality import CATEGORY_MINIMUMS, DEFAULT_MIN_QUALITY


def _write(path: Path, data: np.ndarray) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[-1],
        height=data.shape[-2],
        count=data.shape[0],
        dtype=str(data.dtype),
        transform=from_origin(10, 20, 1, 1),
    ) as dst:
        dst.write(data)


def test_full_pair_and_noninteger_crop(tmp_path):
    lr = np.arange(12 * 5 * 7, dtype=np.float32).reshape(12, 5, 7) / 10000
    hr = np.full((4, 17, 23), 10000, dtype=np.uint16)
    qa = np.zeros((1, 5, 7), dtype=np.uint8)
    _write(tmp_path / "lr.tif", lr)
    _write(tmp_path / "hr.tif", hr)
    _write(tmp_path / "qa.tif", qa)
    pd.DataFrame(
        [
            {
                "id": "x",
                "lr": "lr.tif",
                "hr": "hr.tif",
                "qa": "qa.tif",
                "split": "train",
                "quality_pass": True,
            }
        ]
    ).to_parquet(tmp_path / "metadata.parquet")
    whole = read_pair(
        tmp_path, {"id": "x", "lr": "lr.tif", "hr": "hr.tif", "qa": "qa.tif"}
    )
    assert whole["lr"].shape == (12, 5, 7)
    assert whole["hr"].shape == (4, 17, 23)
    assert np.allclose(whole["hr"], 1)
    crop = WorldStratRealigned(tmp_path, crop_size_lr=(2, 3))[0]
    assert crop["lr"].shape == (12, 2, 3)
    assert crop["hr"].shape[1:] in ((7, 10), (6, 10), (7, 11), (6, 11))


def test_quality_and_split_filter(tmp_path):
    pd.DataFrame(
        [
            {
                "id": "x",
                "lr": "a",
                "hr": "b",
                "qa": "c",
                "split": "train",
                "quality_pass": True,
            },
            {
                "id": "y",
                "lr": "a",
                "hr": "b",
                "qa": "c",
                "split": "test",
                "quality_pass": False,
            },
        ]
    ).to_parquet(tmp_path / "metadata.parquet")
    assert len(WorldStratRealigned(tmp_path, split="train", quality_only=True)) == 1


def test_quality_score_cutoffs_and_disjoint_categories(tmp_path):
    assert CATEGORY_MINIMUMS == {"review": 0.0, "balanced": 0.60, "tight": 0.80}
    rows = [
        {
            "id": str(i),
            "lr": "a",
            "hr": "b",
            "qa": "c",
            "split": "train",
            "quality_score": score,
        }
        for i, score in enumerate((0.2, 0.6, 0.79, 0.8, 1.0))
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "metadata.parquet")
    assert DEFAULT_MIN_QUALITY == pytest.approx(0.6)
    assert len(WorldStratRealigned(tmp_path, min_quality=0.8)) == 2
    assert len(WorldStratRealigned(tmp_path, min_quality="balanced")) == 4
    assert len(WorldStratRealigned(tmp_path, quality_category="review")) == 1
    assert len(WorldStratRealigned(tmp_path, quality_category="balanced")) == 2
    assert len(WorldStratRealigned(tmp_path, quality_category="tight")) == 2
    with pytest.raises(ValueError, match="mutually exclusive"):
        WorldStratRealigned(tmp_path, min_quality=0.5, quality_category="balanced")
    with pytest.raises(ValueError, match="unknown quality"):
        WorldStratRealigned(tmp_path, min_quality="unknown")


def test_conservative_benchmark_protocol_is_explicit_and_fail_closed(tmp_path):
    rows = [
        dict(
            id="keep",
            split="train",
            quality_score=0.60,
            quality_category="balanced",
            cross_split_overlap=False,
        ),
        dict(
            id="flagged",
            split="train",
            quality_score=0.95,
            quality_category="tight",
            cross_split_overlap=True,
        ),
        dict(
            id="low",
            split="train",
            quality_score=0.59,
            quality_category="review",
            cross_split_overlap=False,
        ),
        dict(
            id="val",
            split="val",
            quality_score=0.95,
            quality_category="tight",
            cross_split_overlap=False,
        ),
        dict(
            id="unknown",
            split="unknown",
            quality_score=0.95,
            quality_category="tight",
            cross_split_overlap=False,
        ),
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "metadata.parquet")
    train = WorldStratRealigned(tmp_path, split="train", benchmark=True)
    assert train.metadata["id"].tolist() == ["keep"]
    assert WorldStratRealigned(tmp_path, split="val", benchmark=True).metadata[
        "id"
    ].tolist() == ["val"]
    with pytest.raises(ValueError, match="requires split"):
        WorldStratRealigned(tmp_path, benchmark=True)
    with pytest.raises(ValueError, match="cannot be combined"):
        WorldStratRealigned(tmp_path, split="train", benchmark=True, min_quality=0.8)

    missing = pd.DataFrame(rows).drop(columns="cross_split_overlap")
    missing.to_parquet(tmp_path / "metadata.parquet")
    with pytest.raises(ValueError, match="cross_split_overlap"):
        WorldStratRealigned(tmp_path, split="train", benchmark=True)

    legacy = pd.DataFrame(rows).drop(columns="quality_category", errors="ignore")
    legacy.to_parquet(tmp_path / "metadata.parquet")
    with pytest.raises(ValueError, match="quality_category"):
        WorldStratRealigned(tmp_path, split="train", benchmark=True)

    invalid = pd.DataFrame(rows).astype({"cross_split_overlap": object})
    invalid.loc[0, "cross_split_overlap"] = None
    invalid.to_parquet(tmp_path / "metadata.parquet")
    with pytest.raises(ValueError, match="true or false"):
        WorldStratRealigned(tmp_path, split="train", benchmark=True)

    invalid = pd.DataFrame(rows)
    invalid["quality_category"] = "balanced"
    invalid.loc[0, "quality_score"] = 1.1
    invalid.to_parquet(tmp_path / "metadata.parquet")
    with pytest.raises(ValueError, match=r"finite quality_score.*\[0, 1\]"):
        WorldStratRealigned(tmp_path, split="train", benchmark=True)


def test_dataloader_uses_default_score_cutoff_and_explicit_zero_keeps_all(tmp_path):
    lr = np.zeros((12, 4, 4), dtype=np.float32)
    hr = np.zeros((4, 8, 8), dtype=np.uint16)
    qa = np.zeros((1, 4, 4), dtype=np.uint8)
    _write(tmp_path / "lr.tif", lr)
    _write(tmp_path / "hr.tif", hr)
    _write(tmp_path / "qa.tif", qa)
    pd.DataFrame(
        [
            dict(
                id="low",
                lr="lr.tif",
                hr="hr.tif",
                qa="qa.tif",
                split="train",
                quality_score=0.2,
                quality_category="review",
            ),
            dict(
                id="high",
                lr="lr.tif",
                hr="hr.tif",
                qa="qa.tif",
                split="train",
                quality_score=0.8,
                quality_category="tight",
            ),
        ]
    ).to_parquet(tmp_path / "metadata.parquet")
    options = dict(crop_size_lr=2, crop_size_hr=4, batch_size=1, shuffle=False)
    assert len(make_dataloader(tmp_path, split="train", **options).dataset) == 1
    assert (
        len(make_dataloader(tmp_path, split="train", min_quality=0, **options).dataset)
        == 2
    )
    assert (
        len(
            make_dataloader(
                tmp_path, split="train", quality_only=False, **options
            ).dataset
        )
        == 2
    )


def test_legacy_loader_skips_automatic_cutoff(tmp_path):
    pd.DataFrame([dict(id="old", split="train", quality_score=0.2)]).to_parquet(
        tmp_path / "metadata.parquet"
    )
    assert (
        len(
            make_dataloader(
                tmp_path, split="train", crop_size_lr=2, crop_size_hr=4
            ).dataset
        )
        == 1
    )


def _scene(root, name, shape=(11, 13), scale=2):
    """Encode pixel position in every layer so mismatched transforms stand out."""
    h, w = shape
    labels = (1 + np.arange(h * w).reshape(shape) % 97).astype(np.uint8)
    lr = np.stack([labels.astype(np.float32) + i for i in range(12)])
    high = labels.repeat(scale, 0).repeat(scale, 1)
    hr = np.stack([high.astype(np.uint16) * 100 for _ in range(4)])
    arrays = dict(lr=lr, hr=hr, qa=labels[None] % 16, worldcover=labels[None])
    rec = dict(id=name, quality_pass=True, lr_height=h, lr_width=w)
    for key, array in arrays.items():
        rec[key] = f"{name}-{key}.tif"
        _write(root / rec[key], array)
    with rasterio.open(root / rec["hr"], "r+") as src:
        src.write_mask(high % 5 != 0)
    return rec


def test_fixed_target_uses_fractional_footprint_and_all_valid_contributors(tmp_path):
    rec = _scene(tmp_path, "x", (5, 7))
    data = np.arange(17 * 23, dtype=np.float32).reshape(17, 23)
    _write(tmp_path / rec["hr"], data[None])
    with rasterio.open(tmp_path / rec["hr"], "r+") as src:
        src.write_mask(data != data[7, 11])
    rec["hr_valid"] = "additional-mask.tif"
    _write(tmp_path / rec["hr_valid"], (data != data[-1, -1])[None].astype("uint8"))
    # The crop touches the bottom and right edges of both rasters.
    sample = read_pair(tmp_path, rec, (2, 3, 3, 4), crop_size_hr=(6, 8))

    def overlap(n, start, count):
        bounds = np.linspace(start, n, count + 1)[:, None]
        cells = np.arange(n)
        return np.maximum(
            0, np.minimum(bounds[1:], cells + 1) - np.maximum(bounds[:-1], cells)
        )

    wy, wx = overlap(17, 2 * 17 / 5, 6), overlap(23, 3 * 23 / 7, 8)
    expected = (wy @ data @ wx.T) / (wy.sum(1)[:, None] * wx.sum(1))
    invalid = (data == data[7, 11]) | (data == data[-1, -1])
    valid = (wy @ invalid @ wx.T) == 0
    assert valid.any() and not valid[0, 0] and not valid[-1, -1]
    np.testing.assert_array_equal(sample["hr_valid"], valid)
    np.testing.assert_allclose(sample["hr"][0], np.where(valid, expected, 0), rtol=1e-6)
    np.testing.assert_array_equal(sample["worldcover"], sample["lr"][0])


def test_batched_128_to_512_across_scene_shapes_and_splits(tmp_path):
    a = _scene(tmp_path, "a", (131, 135), scale=5)
    b = _scene(tmp_path, "b", (138, 140), scale=6)
    pd.DataFrame(
        [
            dict(a, split="train"),
            dict(b, split="train"),
            dict(a, split="train", quality_pass=False),
            dict(b, split="unknown"),
            dict(a, split="val"),
        ]
    ).to_parquet(tmp_path / "metadata.parquet")
    opts = dict(crop_size_lr=128, crop_size_hr=512, batch_size=2, quality_only=True)
    train = make_dataloader(tmp_path, split="train", augment=True, seed=7, **opts)
    batch = next(iter(train))
    assert sorted(batch["id"]) == ["a", "b"]
    assert batch["lr"].shape == (2, 12, 128, 128)
    assert batch["hr"].shape == (2, 4, 512, 512)
    assert batch["qa"].shape == batch["worldcover"].shape == (2, 128, 128)
    assert batch["hr_valid"].shape == (2, 512, 512)
    assert batch["lr"].dtype == batch["hr"].dtype == torch.float32
    assert batch["qa"].dtype == batch["worldcover"].dtype == torch.uint8
    assert batch["hr_valid"].dtype == torch.bool
    assert isinstance(train.sampler, torch.utils.data.RandomSampler)
    for split, rec in [("val", a), ("unknown", b)]:
        loader = make_dataloader(tmp_path, split=split, **opts)
        assert isinstance(loader.sampler, torch.utils.data.SequentialSampler)
        row, col = (rec["lr_height"] - 128) // 2, (rec["lr_width"] - 128) // 2
        ref = read_pair(tmp_path, rec, (row, col, 128, 128), crop_size_hr=512)
        for _ in range(2):
            batch = next(iter(loader))
            assert batch["id"] == [rec["id"]]
            for key in ("lr", "hr", "hr_valid", "worldcover", "qa"):
                np.testing.assert_array_equal(batch[key][0], ref[key])


@pytest.mark.parametrize("shape,orientations", [((5, 5), 8), ((5, 7), 4)])
def test_augmentation_matches_all_layers_and_preserves_shape(
    tmp_path, shape, orientations
):
    rec = _scene(tmp_path, "x")
    pd.DataFrame([rec]).to_parquet(tmp_path / "metadata.parquet")
    output = tuple(2 * n for n in shape)
    ds = WorldStratRealigned(
        tmp_path,
        crop_size_lr=shape,
        crop_size_hr=output,
        crop_mode="center",
        augment=True,
        seed=17,
    )
    center = read_pair(tmp_path, rec, (3, (13 - shape[1]) // 2, *shape))["lr"][0]
    expected = {
        np.rot90(x, k).tobytes()
        for x in (center, np.fliplr(center))
        for k in range(0, 4, 1 if orientations == 8 else 2)
    }
    seen = set()
    for _ in range(48):
        item = ds[0]
        low = item["lr"][0].numpy()
        seen.add(low.tobytes())
        assert low.shape == shape and item["hr"].shape == (4, *output)
        np.testing.assert_array_equal(item["lr"][11], low + 11)
        np.testing.assert_array_equal(item["worldcover"], low)
        np.testing.assert_array_equal(item["qa"], low % 16)
        high = low.repeat(2, 0).repeat(2, 1)
        np.testing.assert_array_equal(item["hr_valid"], high % 5 != 0)
        np.testing.assert_allclose(
            item["hr"][0], np.where(high % 5 != 0, high / 100, 0)
        )
    assert seen == expected


def test_random_crops_reproducible_across_runs_and_distinct_per_worker(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    rec = _scene(tmp_path, "x")
    pd.DataFrame([dict(rec, split="train")]).to_parquet(tmp_path / "metadata.parquet")

    def stream(worker_seed):
        info = SimpleNamespace(seed=worker_seed) if worker_seed is not None else None
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: info)
        loader = make_dataloader(
            tmp_path, split="train", crop_size_lr=(3, 4), crop_size_hr=(6, 8), seed=12
        )
        return [next(iter(loader))["lr"].numpy().tobytes() for _ in range(5)]

    first = stream(None)
    assert first == stream(None) and len(set(first)) > 1
    assert stream(1234) == stream(1234) != stream(1235)


def test_small_subsets_empty_splits_and_custom_sampling(tmp_path):
    a = _scene(tmp_path, "a")
    b = _scene(tmp_path, "b")
    pd.DataFrame([dict(a, split="train"), dict(b, split="train")]).to_parquet(
        tmp_path / "metadata.parquet"
    )
    opts = dict(split="train", crop_size_lr=(1, 3), crop_size_hr=(2, 6), augment=True)
    custom = make_dataloader(tmp_path, batch_sampler=[[1, 0]], **opts)
    batch = next(iter(custom))
    assert batch["id"] == ["b", "a"]
    assert batch["lr"].shape == (2, 12, 1, 3)
    assert next(iter(make_dataloader(tmp_path, sampler=[1], **opts)))["id"] == ["b"]

    pd.DataFrame([a]).to_parquet(tmp_path / "metadata.parquet")
    assert list(make_dataloader(tmp_path, **opts)) == []
    assert len(WorldStratRealigned(tmp_path, split="unknown")) == 1
    with pytest.raises(ValueError, match="both crop_size_lr and crop_size_hr"):
        make_dataloader(tmp_path, split="train", crop_size_lr=4, crop_size_hr=None)


@pytest.mark.parametrize(
    "opts,match",
    [
        (dict(crop_size_lr=0), "crop_size_lr"),
        (dict(crop_size_lr=(2, -1)), "crop_size_lr"),
        (dict(crop_size_lr=1.5), "crop_size_lr"),
        (dict(crop_size_hr=4), "requires crop_size_lr"),
        (dict(crop_size_lr=1, crop_size_hr=(4,)), "crop_size_hr"),
        (dict(crop_mode="invalid"), "crop_mode"),
        (dict(crop_size_lr=12, crop_size_hr=48), "exceeds LR shape"),
    ],
)
def test_invalid_crops_raise(tmp_path, opts, match):
    pd.DataFrame([_scene(tmp_path, "x")]).to_parquet(tmp_path / "metadata.parquet")
    with pytest.raises(ValueError, match=match):
        WorldStratRealigned(tmp_path, **opts)[0]
