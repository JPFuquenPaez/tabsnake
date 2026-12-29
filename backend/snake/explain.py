"""Explainability (design §4.9): SHAP contributions per decision.

Per-tick inspection: SHAP contributions per decision (e.g. danger_ahead
pushing against "forward"). Artifacts stored per episode in object storage;
the replay UI renders waterfalls.

SHAP runs against the WARM estimator (KV-cached) — the same estimator that
produced the tick's probabilities. The MPS guard serializes the compute.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .encoder import FEATURES_V1


def shap_available() -> bool:
    try:
        import shap  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def get_shap_values(estimator: Any, X_sample: np.ndarray) -> dict[str, Any]:
    """SHAP contributions for a batch of state rows (design §4.9).

    Returns a JSON-safe structure: per row, per move-class, feature →
    contribution. The replay UI renders waterfalls from this.
    """
    if not shap_available():
        raise RuntimeError("shap is not installed — install the science extras (uv sync --group science)")
    from tabicl.shap import get_shap_values as tabicl_shap

    sv = tabicl_shap(
        estimator=estimator,
        X_test=X_sample,
        attribute_names=list(FEATURES_V1),
    )
    return _to_json_safe(sv)


def _to_json_safe(value: Any) -> Any:
    """numpy/pandas → JSON-serializable Python (arrays → nested lists)."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return [_to_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
