"""Inference runtime resolution + MPS serialization guard (design §4.5).

TabICL runs locally (public weights, no token). Device auto-selection
matches upstream: CUDA → XPU → MPS → CPU. On Apple Metal, concurrent command
encoders crash the worker, so all estimator compute is serialized behind a
process-wide reentrant lock when MPS is active (queued instead of crashed).
"""
from __future__ import annotations

import functools
import os
import threading
from typing import Any

# Mutable at runtime so the UI can switch devices without a restart.
SNAKE_DEVICE = os.environ.get("SNAKE_DEVICE", "auto")

# Human labels for the compute device — surfaced by /api/v1/monitoring and
# stamped on every session so the UI can say "Apple GPU (Metal)", not "mps".
DEVICE_LABELS = {
    "cpu": "CPU",
    "cuda": "NVIDIA GPU (CUDA)",
    "xpu": "Intel GPU (XPU)",
    "mps": "Apple GPU (Metal)",
}

_MPS_NOTE = "Metal (MPS) forbids concurrent command encoders — estimator calls are serialized."

# Pinned model identity (design §4.5): checkpoint + package versions are
# PINNED per session; checkpoints are provisioned at deploy time, never
# downloaded on the request path. The pinned version below is stamped on
# every session and reported by /api/v1/monitoring.
PINNED_CLASSIFIER_CKPT = "tabicl-classifier-v2-20260212.ckpt"
PINNED_TABICL_VERSION = "tabicl-2.2.0"
TABICL_HF_REPO = "jingang/TabICL"


def _default_device() -> str:
    """Best available device: CUDA → XPU → Apple Metal (MPS) → CPU (upstream order)."""
    override = os.environ.get("SNAKE_DEVICE")
    if override and override != "auto":
        return override
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch, "xpu", None) and torch.xpu.is_available():
            return "xpu"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001 — torch missing/unusable → CPU
        pass
    return "cpu"


def resolve_device() -> str:
    global SNAKE_DEVICE
    if SNAKE_DEVICE == "auto" or not SNAKE_DEVICE:
        SNAKE_DEVICE = _default_device()
    return SNAKE_DEVICE


def device_label(device: str | None = None) -> str:
    d = device or SNAKE_DEVICE
    return DEVICE_LABELS.get(d, (d or "cpu").upper())


# Metal (MPS) forbids concurrent command encoders — two request threads
# computing at once crash the worker. FastAPI runs sync endpoints in a
# threadpool and the tick loop + SHAP probes + context builds can overlap,
# so estimator compute is serialized behind this process-wide lock when MPS
# is active. Reentrant: SHAP re-entering predict_proba cannot self-deadlock.
_MODEL_COMPUTE_LOCK = threading.RLock()


def _locked(fn: Any) -> Any:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with _MODEL_COMPUTE_LOCK:
            return fn(*args, **kwargs)

    return wrapper


def mps_guard(estimator: Any) -> Any:
    """Serialize GPU access across threads when running on Apple Metal.

    Wraps the estimator's public compute entry points (fit / predict /
    predict_proba) so two threads never submit MPS work at the same time.
    No-op on CPU/CUDA/XPU.
    """
    if resolve_device() != "mps":
        return estimator
    for name in ("fit", "predict", "predict_proba", "predict_df"):
        original = getattr(estimator, name, None)
        if callable(original):
            try:
                setattr(estimator, name, _locked(original))
            except (AttributeError, TypeError):  # noqa: BLE001 — leave unwrapped
                pass
    return estimator


def runtime_info() -> dict[str, Any]:
    """Device/runtime metadata for /api/v1/monitoring and session stamps."""
    d = resolve_device()
    info: dict[str, Any] = {
        "device": d,
        "device_label": device_label(d),
        "tabicl_available": False,
        "checkpoint": PINNED_CLASSIFIER_CKPT,
        "checkpoint_cached": False,
        "weights_dir": None,
    }
    try:
        import tabicl  # noqa: F401

        info["tabicl_available"] = True
    except Exception:  # noqa: BLE001
        return info
    try:
        from huggingface_hub import constants, hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

        info["weights_dir"] = str(constants.HF_HUB_CACHE)
        try:
            path = hf_hub_download(
                repo_id=TABICL_HF_REPO,
                filename=PINNED_CLASSIFIER_CKPT,
                local_files_only=True,
            )
            info["checkpoint_cached"] = True
            info["checkpoint_path"] = str(path)
        except (EntryNotFoundError, LocalEntryNotFoundError, Exception):  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass
    if d == "mps":
        info["mps_note"] = _MPS_NOTE
    return info
