"""SHAP contract tests (design §4.9) — hermetic: no shap/matplotlib needed.

get_shap_values builds the JSON contract the replay UI renders waterfalls
from. The previous implementation passed the raw shap.Explanation through
a generic converter that str()'d it — a "successful" call that serialized
to a useless repr. These tests lock the typed contract: feature names,
class order, [rows][features][classes] values, base values, and the
refusal to mislabel attributions when explainer outputs ≠ estimator
classes.

tabicl.shap is faked via sys.modules so the fast suite — and CI, which
does not install the science extras — exercises the real conversion code
without the heavy import chain.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.snake.encoder import FEATURES_V1
from backend.snake.explain import get_shap_values

CLASSES = ["up", "down", "left", "right"]
X_ROW = np.zeros((1, len(FEATURES_V1)))


def _fake_tabicl_shap(monkeypatch, values, base_values=None):
    """Inject a fake tabicl.shap whose get_shap_values returns an
    Explanation-shaped object (ndarray values / base_values)."""

    def _get_shap_values(estimator, X_test, attribute_names=None, **kwargs):
        assert list(attribute_names) == list(FEATURES_V1)
        assert X_test.shape == (1, len(FEATURES_V1))
        return SimpleNamespace(values=values, base_values=base_values)

    monkeypatch.setitem(sys.modules, "tabicl.shap",
                        SimpleNamespace(get_shap_values=_get_shap_values))


def test_contract_is_typed_and_json_safe(monkeypatch):
    values = np.arange(
        len(FEATURES_V1) * 4, dtype=np.float64
    ).reshape(1, len(FEATURES_V1), 4)
    base = np.zeros((1, 4))
    _fake_tabicl_shap(monkeypatch, values, base_values=base)

    sv = get_shap_values(SimpleNamespace(classes_=CLASSES), X_ROW)

    assert sv["feature_names"] == list(FEATURES_V1)
    assert sv["classes"] == CLASSES
    assert sv["values"] == values.tolist()  # nested lists, not ndarray/str
    assert sv["base_values"] == base.tolist()
    assert isinstance(sv["values"][0][0][0], float)


def test_single_output_explainer_gains_a_class_axis(monkeypatch):
    """A 2-D [rows][features] Explanation (single-output explainer) is
    restored to [rows][features][1] so the class axis always exists."""
    _fake_tabicl_shap(monkeypatch, np.ones((1, len(FEATURES_V1))))

    sv = get_shap_values(SimpleNamespace(classes_=["up"]), X_ROW)

    assert sv["classes"] == ["up"]
    assert len(sv["values"][0][0]) == 1  # class axis restored
    assert sv["base_values"] is None


def test_output_class_mismatch_refuses_instead_of_mislabeling(monkeypatch):
    values = np.zeros((1, len(FEATURES_V1), 2))  # 2 outputs for 4 classes
    _fake_tabicl_shap(monkeypatch, values)

    with pytest.raises(RuntimeError, match="refusing to mislabel"):
        get_shap_values(SimpleNamespace(classes_=CLASSES), X_ROW)
