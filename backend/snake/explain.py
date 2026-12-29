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
    """True only when the tabicl.shap path can actually import: it needs
    BOTH shap and matplotlib (tabicl.shap imports matplotlib at module
    level for its own plotting helpers, which this project never calls —
    checking merely `import shap` reported available while the endpoint
    500'd on the missing matplotlib)."""
    try:
        from tabicl.shap import get_shap_values  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def get_shap_values(estimator: Any, X_sample: np.ndarray) -> dict[str, Any]:
    """SHAP contributions for a batch of state rows (design §4.9).

    Returns a typed, JSON-safe contract the replay UI renders waterfalls
    from. A raw shap.Explanation is NOT JSON-serializable — the previous
    generic conversion str()'d it into a useless repr:

      feature_names — the 35 schema-v1 features
      classes       — the estimator's class order (move names)
      values        — [rows][features][classes]: each feature's contribution
                      to each class's score
      base_values   — the all-NaN-background baseline (or None)
    """
    if not shap_available():
        raise RuntimeError("shap is not installed — install the science extras (uv sync --group science)")
    from tabicl.shap import get_shap_values as tabicl_shap

    sv = tabicl_shap(
        estimator=estimator,
        X_test=X_sample,
        attribute_names=list(FEATURES_V1),
    )
    values = np.asarray(sv.values, dtype=np.float64)
    if values.ndim == 2:  # single-output explainer → restore the class axis
        values = values[:, :, np.newaxis]
    classes = [str(c) for c in estimator.classes_]
    if values.shape[-1] != len(classes):
        raise RuntimeError(
            f"shap produced {values.shape[-1]} output(s) for {len(classes)} classes — "
            "refusing to mislabel attributions"
        )
    base = getattr(sv, "base_values", None)
    return {
        "feature_names": list(FEATURES_V1),
        "classes": classes,
        "values": _to_json_safe(values),
        "base_values": _to_json_safe(np.asarray(base, dtype=np.float64))
        if base is not None
        else None,
    }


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
