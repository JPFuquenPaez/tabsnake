"""Calibration endpoint regression tests (design §4.8 reliability report).

The endpoint is exercised with a fake warm estimator and a fake stored
context — no model, no disk. The estimator's confidence rows are engineered
so each bin's TRUE mean differs from the bin's lower-bound label.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend import app as app_module  # noqa: E402
from backend.snake.encoder import N_FEATURES, SCHEMA_VERSION  # noqa: E402
from backend.snake.rules import MOVES  # noqa: E402
from backend.snake.tabicl_runner import warm_context_version  # noqa: E402

CTX_ID = "ctx-cal"

# predict_proba rows: argmax classes 0, 1, 2 with confidences 0.72 / 0.76 / 0.95.
_ROWS = np.asarray(
    [
        [0.72, 0.10, 0.09, 0.09],
        [0.10, 0.76, 0.07, 0.07],
        [0.03, 0.02, 0.95, 0.00],
    ]
)
# true labels: rows 0 and 2 correct, row 1 wrong (true class 2, predicted 1)
_YCAL = [0, 2, 2]


class FakeEstimator:
    def __init__(self):
        self.classes_ = list(MOVES)

    def predict_proba(self, X):
        assert len(X) == len(_ROWS)
        return _ROWS


class FakeRepo:
    async def get_context(self, ctx_id):
        return SimpleNamespace(schema_version=SCHEMA_VERSION, storage_uri="fake://ctx")


class FakeArtifacts:
    def load_npz(self, uri):
        return {
            "calibration": np.zeros((len(_YCAL), N_FEATURES)),
            "calibration_y": np.asarray(_YCAL, dtype=np.int64),
        }


@pytest.fixture
async def api(monkeypatch):
    worker = SimpleNamespace(
        registry={
            warm_context_version(CTX_ID, 8, 0.9): SimpleNamespace(estimator=FakeEstimator())
        }
    )
    storage = SimpleNamespace(repo=FakeRepo(), artifacts=FakeArtifacts())
    monkeypatch.setattr(app_module, "worker", worker)
    monkeypatch.setattr(app_module, "storage", storage)
    monkeypatch.setattr(app_module, "artifacts", storage.artifacts)
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


class TestCalibration:
    async def test_bin_means_are_the_actual_bin_means(self, api):
        """Regression: mean_confidence was the bucket's lower-bound label
        (float("0.7") == 0.7), not the mean of the confidences in the bin —
        and MOVES was never imported at module level, so any real call
        raised NameError (500)."""
        resp = await api.post(f"/api/v1/contexts/{CTX_ID}/calibration")
        assert resp.status_code == 200, resp.text
        report = resp.json()
        curve = {row["bucket"]: row for row in report["reliability_curve"]}
        assert curve["0.7"]["n"] == 2
        # (0.72 + 0.76) / 2 — the old code reported the label 0.7
        assert curve["0.7"]["mean_confidence"] == pytest.approx(0.74)
        assert curve["0.7"]["accuracy"] == pytest.approx(0.5)  # one of two correct
        assert curve["0.9"]["n"] == 1
        assert curve["0.9"]["mean_confidence"] == pytest.approx(0.95)  # old: 0.9
        assert curve["0.9"]["accuracy"] == pytest.approx(1.0)
        assert report["accuracy_vs_teacher"] == pytest.approx(2 / 3)
        assert report["n"] == 3
        assert report["target"] == "teacher-label"

    async def test_unknown_config_is_a_409_not_an_error(self, api):
        resp = await api.post("/api/v1/contexts/ctx-other/calibration")
        assert resp.status_code == 409
