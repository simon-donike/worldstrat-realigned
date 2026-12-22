import json
import zipfile

import numpy as np
import pytest

from worldstrat_realigned import cli, pipeline, source, inventory
from worldstrat_realigned.publish import publish


def test_experiment_keeps_its_own_outputs_and_reads_shared_license(tmp_path):
    root = tmp_path.resolve()
    run = cli.run_root(root, "trial-01")
    assert cli.run_root(root, None) == root
    (root / "cache").mkdir()
    license = root / "cache" / "LICENSE.txt"
    license.write_text("Shared license")
    checkpoint = pipeline.checkpoint(run, "demo")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(json.dumps({"pair": {"id": "demo"}, "revisits": []}))
    publish(run, ["demo"], source_root=root)
    assert (run / "release" / "LICENSE.txt").read_bytes() == license.read_bytes()
    assert not (root / "release").exists()
    assert not pipeline.checkpoint(root, "demo").exists()
    assert not (run / "cache" / "spot").exists()
    for name in ("", "..", ".", "/absolute", "a/b", "../release", "a\\b"):
        with pytest.raises(ValueError):
            cli.run_root(root, name)
    (root / "experiments" / "other").symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError):
        cli.run_root(root, "other")


def test_encoding_preserves_bright_surfaces_and_counts_only_valid_samples():
    x = np.array([[[1.0245, 0.99, -0.1, 7.5, 0.0, np.nan]]], np.float32)
    encoded, clipped = pipeline.encode_hr(x, np.isfinite(x[0]))
    assert encoded.tolist() == [[[10245, 9900, 0, 65535, 0, 0]]]
    assert clipped == pytest.approx(2 / 5)


def test_area_metrics_compare_same_clear_pixels():
    raw = np.full((4, 8, 8), 5000, np.uint16)
    corrected = np.full_like(raw, 2500)
    mask = np.ones((8, 8), bool)
    mask[:2, :2] = False
    lr = np.full((12, 4, 4), 0.25, np.float32)
    qa = np.zeros((4, 4), np.uint8)
    qa[1, 1] = 2
    lr[:, 1, 1] = 1.0
    stats = pipeline.output_metrics(raw, mask, corrected, mask, lr, qa)
    assert stats["area_pixels"] == 14
    assert stats["area_mae_before"] == pytest.approx(0.25)
    assert stats["area_mae_after"] == 0
    assert (
        pipeline.output_metrics(raw, mask, corrected, mask, lr, qa + 1)[
            "area_mae_after"
        ]
        is None
    )


def test_inventory_checks_original_files_and_sidecars(tmp_path):
    records = [
        {
            "n": n,
            "bounds": [0, 0, 1, 1],
            "split": "val",
            "highres_date": "2020-01-01",
            "lowres_date": "2020-01-02",
        }
        for n in range(1, 17)
    ]
    for name in ("spot", "pan", "rgbn", "s2"):
        (tmp_path / name).mkdir()
    with zipfile.ZipFile(tmp_path / "hr.zip", "w") as archive:
        for folder, product in (("spot", "ps"), ("pan", "pan"), ("rgbn", "rgbn")):
            payload = product.encode()
            archive.writestr(f"hr_dataset/A/A_{product}.tiff", payload)
            (tmp_path / folder / (source.key("A") + ".tif")).write_bytes(payload)
        hr = archive.infolist()
    lr_path = source.cache_path(tmp_path, "A", source.LR)
    with zipfile.ZipFile(lr_path, "w") as archive:
        for n in range(1, 17):
            archive.writestr(f"lr_dataset/A/L2A/A-{n}-L2A_data.tiff", bytes([n]))
            archive.writestr(f"lr_dataset/A/L2A/A-{n}.metadata", b"{}")
        lr = archive.infolist()
    row = inventory._check_tile(tmp_path, "A", records, hr, lr, True)
    assert len(row["s2_members"]) == 32
    assert row["s2_visits"][9].endswith("-10-L2A_data.tiff")
    assert (tmp_path / row["pan"]).read_bytes() == b"pan"
    (tmp_path / row["rgbn"]).write_bytes(b"oops")
    with pytest.raises(IOError, match="rgbn"):
        inventory._check_tile(tmp_path, "A", records, hr, lr, True)
    with zipfile.ZipFile(lr_path, "a") as archive:
        archive.writestr("extra", b"changed")
    with pytest.raises(IOError, match="L2A archive"):
        inventory._check_tile(tmp_path, "A", records, hr, lr, False)
