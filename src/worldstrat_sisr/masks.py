"""Sentinel-2 validity and cloud masks.

The WorldStrat L2A archive contains Sentinel-Hub ``CLM``, ``CLP`` and
``dataMask`` layers.  This module turns those layers into a compact bit mask
that can be carried through the alignment pipeline.  The implementation is
deliberately dependency-light.  CloudSEN12 inference is optional and is only
loaded when a model path is explicitly supplied.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any, Mapping

import numpy as np

# Bit values in the returned QA raster.  Bit 3 (8) is reserved by the builder
# for invalid HR pixels, so this module never sets it.
INVALID = np.uint8(1)
CLOUD = np.uint8(2)
SHADOW = np.uint8(4)

# Sen2Cor SCL values.  Snow/ice is intentionally treated as invalid for a
# cross-sensor optical pair, while remaining distinguishable through metrics.
SCL_SHADOW = {3}
SCL_CLOUD = {8, 9, 10}
# SCL 11 is snow/ice and is valid terrain for this optical benchmark.  Dark
# features (2) are retained as valid observations and can be filtered later by
# the quality policy. Only no-data and saturated/defective pixels are invalid.
SCL_INVALID = {0, 1}
SCL_SNOW = {11}

# Pinned CloudSEN12 L2A TorchScript artifact.  The archive's CLP layer is an
# 8-bit cloud-probability raster in the 0..255 range, so no scale inference is
# performed at runtime.
CLOUDSEN12_MODEL_URL = (
    "https://huggingface.co/isp-uv-es/cloudsen12_models/resolve/main/"
    "cloudsen12-s2-l2a-1.0.0.pt"
)
CLOUDSEN12_MODEL_SHA256 = (
    "3bd7e691020d6231309bc17665fedfebffcf08cb1fb4906c3ac905f080be2aee"
)
CLP_CLOUD_THRESHOLD = 127.5

_MODEL_CACHE: dict[str, Any] = {}


def _array(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    if value is None:
        return np.zeros(shape, dtype=np.float32)
    out = np.asarray(value)
    if out.shape != shape:
        raise ValueError(f"{name} has shape {out.shape}, expected {shape}")
    return out


def _json_number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _model_cloud_shadow(
    lr: np.ndarray, model_path: str | Path
) -> tuple[np.ndarray, np.ndarray]:
    """Run an explicitly supplied CloudSEN12-compatible model.

    Models in the CloudSEN12 package expose either ``predict`` or are callable.
    The result may be a ``(H, W)`` cloud mask, a ``(2, H, W)`` cloud/shadow
    stack, or a ``(H, W, 2)`` stack.  We keep this adapter intentionally small
    so a TorchScript model can be used without making torch a core dependency.
    """
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("CloudSEN12 inference requires torch") from exc

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    cache_key = str(path)
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = torch.jit.load(str(path), map_location="cpu")
        model.eval()
        _MODEL_CACHE[cache_key] = model
    x = np.asarray(lr, dtype=np.float32)
    # CloudSEN12 models conventionally use NCHW and reflectance in [0, 1].
    # The U-Net has four encoder/decoder stages and requires dimensions
    # divisible by 32. WorldStrat's 157x159 L2A rasters therefore need only
    # zero padding for inference. Crop the logits back to the source grid.
    padded_h = ((x.shape[-2] + 31) // 32) * 32
    padded_w = ((x.shape[-1] + 31) // 32) * 32
    tensor = torch.from_numpy(x[None])
    if (padded_h, padded_w) != x.shape[-2:]:
        tensor = torch.nn.functional.pad(
            tensor, (0, padded_w - x.shape[-1], 0, padded_h - x.shape[-2])
        )
    with torch.inference_mode():
        result = model(tensor)
    if isinstance(result, (tuple, list)):
        result = result[0]
    out = result.detach().cpu().numpy()
    out = np.asarray(out)
    if out.ndim == 4 and out.shape[0] == 1:
        out = out[0]
    out = out[..., : x.shape[-2], : x.shape[-1]]
    if out.ndim == 3 and out.shape[0] in (1, 2, 4):
        probs = out
    elif out.ndim == 3 and out.shape[-1] in (1, 2):
        probs = np.moveaxis(out, -1, 0)
    elif out.ndim == 2:
        probs = out[None]
    else:
        raise ValueError(f"unsupported cloud model output shape {out.shape}")
    if probs.shape[-2:] != x.shape[-2:]:
        raise ValueError(
            f"cloud model returned {probs.shape[-2:]}, expected {x.shape[-2:]}"
        )
    probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    if probs.shape[0] == 4:
        # CloudSEN12's published L2A model uses the documented class order
        # clear, thick-cloud, thin-cloud, cloud-shadow.
        if probs.min() < 0 or probs.max() > 1:
            cloud_logits = probs[1:3]
            shadow_logits = probs[3]
            classes = np.argmax(probs, axis=0)
            cloud = (classes == 1) | (classes == 2)
            shadow = classes == 3
        else:
            classes = np.argmax(probs, axis=0)
            cloud = (classes == 1) | (classes == 2)
            shadow = classes == 3
    elif probs.shape[0] == 1:
        cloud = probs[0] >= 0.5
        shadow = np.zeros_like(cloud)
    else:
        # A two-channel segmentation output is interpreted as cloud/shadow
        # probabilities.  Some TorchScript models return logits, so sigmoid
        # only when values fall outside [0, 1].
        if probs.min() < 0 or probs.max() > 1:
            probs = 1.0 / (1.0 + np.exp(-np.clip(probs, -30, 30)))
        cloud, shadow = probs[0] >= 0.5, probs[1] >= 0.5
    return cloud.astype(bool), shadow.astype(bool)


def prepare_model(
    path: str | Path,
    *,
    sha256: str | None = None,
    download: bool = False,
) -> Path:
    """Validate a locally supplied CloudSEN12 TorchScript model.

    The dataset build never silently downloads model weights.  A caller may
    download the pinned public weight separately and pass its complete path.
    ``sha256`` can be supplied to make that download reproducible.
    """
    model = Path(path).expanduser().resolve()
    expected_sha = sha256 or CLOUDSEN12_MODEL_SHA256
    if not model.is_file() and download:
        model.parent.mkdir(parents=True, exist_ok=True)
        part = model.with_suffix(".pt.part")
        urllib.request.urlretrieve(CLOUDSEN12_MODEL_URL, part)
        if hashlib.sha256(part.read_bytes()).hexdigest() != expected_sha:
            raise ValueError("model SHA-256 mismatch")
        part.replace(model)
    if not model.is_file():
        raise FileNotFoundError(f"CloudSEN12 model not found: {model}")
    if sha256 or download or model.name == "cloudsen12-s2-l2a-1.0.0.pt":
        digest = hashlib.sha256()
        with model.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if actual.lower() != expected_sha.lower():
            raise ValueError(
                f"model SHA-256 mismatch: expected {expected_sha}, got {actual}"
            )
    return model


def build_mask(
    lr: np.ndarray,
    layers: Mapping[str, Any],
    model_path: str | Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a Sentinel-2 QA bit mask.

    Parameters
    ----------
    lr:
        Reflectance array with shape ``(12, H, W)``.  It is used only by the
        optional CloudSEN12 model and is validated in all cases.
    layers:
        Raster layers named ``CLM``, ``CLP`` and ``dataMask``.  ``SCL`` is
        preferred when present.  Values are accepted as either float or int.
    model_path:
        Optional TorchScript CloudSEN12-compatible model.  Inference errors are
        reported in metrics and the deterministic archive masks are retained.
    """
    data = np.asarray(lr)
    if data.ndim != 3 or data.shape[0] != 12:
        raise ValueError(f"lr must have shape (12, H, W), got {data.shape}")
    h, w = data.shape[-2:]
    shape = (h, w)
    data_mask = _array(layers.get("dataMask"), shape, "dataMask")
    clm = _array(layers.get("CLM"), shape, "CLM")
    clp = _array(layers.get("CLP"), shape, "CLP")
    scl_raw = layers.get("SCL")
    scl = None if scl_raw is None else _array(scl_raw, shape, "SCL")

    qa = np.zeros(shape, dtype=np.uint8)
    # Sentinel-Hub dataMask is one for valid pixels. Missing/non-finite LR
    # values are invalid independent of the ancillary mask.
    valid = (data_mask > 0) & np.all(np.isfinite(data), axis=0)
    qa[~valid] |= INVALID

    source = "SCL+archive_masks" if scl is not None else "archive_masks"
    cloud = np.zeros(shape, dtype=bool)
    shadow = np.zeros(shape, dtype=bool)
    if scl is not None:
        classes = np.rint(scl).astype(np.int16)
        cloud |= np.isin(classes, list(SCL_CLOUD))
        shadow |= np.isin(classes, list(SCL_SHADOW))
        qa[(np.isin(classes, list(SCL_INVALID)) | ~valid)] |= INVALID
    # CLM is a binary cloud label. WorldStrat's CLP is an 8-bit 0..255
    # probability layer. Keep this explicit because silently guessing the
    # scale changes the selected revisit and therefore the dataset itself.
    cloud |= clm >= 0.5
    cloud |= clp >= CLP_CLOUD_THRESHOLD
    qa[cloud] |= CLOUD

    inference_error = None
    # The archive's SCL is the preferred deterministic source. The learned
    # model is an optional fallback for older records with no SCL layer.
    if model_path is not None and scl is None:
        try:
            model_cloud, model_shadow = _model_cloud_shadow(
                data,
                (
                    model_path
                    if str(model_path) in _MODEL_CACHE
                    else prepare_model(model_path)
                ),
            )
            cloud |= model_cloud
            shadow |= model_shadow
            source += "+CloudSEN12"
        except Exception as exc:  # keep deterministic masks usable
            inference_error = f"{type(exc).__name__}: {exc}"
    qa[cloud] |= CLOUD
    qa[shadow & ~cloud] |= SHADOW
    snow = (
        np.zeros(shape, dtype=bool)
        if scl is None
        else np.isin(np.rint(scl).astype(np.int16), list(SCL_SNOW))
    )
    clear = valid & ~cloud & ~shadow
    denom = float(h * w) if h and w else 1.0
    metrics: dict[str, Any] = {
        "clear_fraction": float(clear.sum() / denom),
        "cloud_fraction": float(cloud.sum() / denom),
        "shadow_fraction": float(shadow.sum() / denom),
        "invalid_fraction": float((~valid).sum() / denom),
        "snow_fraction": float((snow & valid).sum() / denom),
        "mask_source": source,
        "n_pixels": int(h * w),
    }
    if inference_error is not None:
        metrics["model_error"] = inference_error
    return qa, metrics


def write_metrics(path: str | Path, metrics: Mapping[str, Any]) -> None:
    """Write mask metrics as stable, UTF-8 JSON (small pipeline convenience)."""
    Path(path).write_text(
        json.dumps(dict(metrics), sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
