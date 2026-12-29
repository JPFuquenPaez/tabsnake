"""Unit tests for SnakeInferenceWorker warm-estimator registry semantics.

The TabICL classifier is replaced with a deterministic fake (no downloads,
no compute): these tests cover registry keying and batch routing, not
model quality.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.snake.rules import MOVES  # noqa: E402
from backend.snake.tabicl_runner import (  # noqa: E402
    ModelUnavailable,
    SnakeInferenceWorker,
    warm_context_version,
)

X_CTX = np.zeros((8, 5), dtype=np.float64)
Y_CTX = np.zeros(8, dtype=np.int64)


class FakeClassifier:
    """Records build config; answers predict_proba with a signature row."""

    built: ClassVar[list[FakeClassifier]] = []

    def __init__(self, n_estimators=8, softmax_temperature=0.9, **kwargs):
        self.n_estimators = n_estimators
        self.temperature = softmax_temperature
        self.classes_ = list(MOVES)
        FakeClassifier.built.append(self)

    def fit(self, X, y):
        self.n_fit_rows = len(X)
        return self

    def predict_proba(self, X):
        # column 0 carries the marker (n_estimators) so the caller can tell
        # WHICH estimator answered
        rows = np.full((len(X), len(MOVES)), 0.1)
        rows[:, 0] = self.n_estimators
        return rows


@pytest.fixture
def worker(monkeypatch):
    FakeClassifier.built = []
    monkeypatch.setattr("tabicl.TabICLClassifier", FakeClassifier)
    return SnakeInferenceWorker(inference_timeout_s=5.0)


def _batch(context_version: str) -> dict:
    return {
        "context_version": context_version,
        "session_id": "sess",
        "generation": 0,
        "pause_epoch": 0,
        "tick_id": 3,
        "board_ids": [0, 1],
        "state_rows": [[0.0] * 5, [0.0] * 5],
    }


class TestWarmContextVersion:
    def test_key_includes_inference_config(self):
        base = warm_context_version("ctx", 8, 0.9)
        assert base == warm_context_version("ctx", 8, 0.9)
        assert base != warm_context_version("ctx", 16, 0.9)
        assert base != warm_context_version("ctx", 8, 1.5)
        assert base != warm_context_version("other", 8, 0.9)

    def test_parse_round_trips(self):
        from backend.snake.tabicl_runner import parse_warm_context_version

        for ctx_id, ne, t in (("ctx", 8, 0.9), ("uuid-4-2", 16, 1.5), ("x", 1, 3.0)):
            key = warm_context_version(ctx_id, ne, t)
            assert parse_warm_context_version(key) == (ctx_id, ne, t)

    def test_parse_rejects_malformed_keys(self):
        from backend.snake.tabicl_runner import parse_warm_context_version

        for bad in ("", "ctx", "ctx#ne8", "ctx#8#t0.9", "ctx#nez#t0.9", "ctx#ne8#x0.9"):
            with pytest.raises(ValueError, match="malformed warm-context key"):
                parse_warm_context_version(bad)


class TestRegistrySeparation:
    async def test_two_configs_do_not_overwrite(self, worker):
        """Regression: the registry was keyed by context_id alone, so a second
        session with a different n_estimators silently replaced the estimator
        the first live session was using."""
        v8 = warm_context_version("ctx", 8, 0.9)
        v16 = warm_context_version("ctx", 16, 0.9)
        await worker.prepare_context(X_CTX, Y_CTX, v8, n_estimators=8, temperature=0.9, seed=1)
        await worker.prepare_context(X_CTX, Y_CTX, v16, n_estimators=16, temperature=0.9, seed=1)
        assert set(worker.registry) == {v8, v16}
        # both estimators still exist and were fit
        assert sorted(w.estimator.n_estimators for w in worker.registry.values()) == [8, 16]

    async def test_decide_batch_routes_to_its_own_config(self, worker):
        v8 = warm_context_version("ctx", 8, 0.9)
        v16 = warm_context_version("ctx", 16, 0.9)
        await worker.prepare_context(X_CTX, Y_CTX, v8, n_estimators=8, temperature=0.9, seed=1)
        await worker.prepare_context(X_CTX, Y_CTX, v16, n_estimators=16, temperature=0.9, seed=1)

        d8 = await worker.decide_batch(_batch(v8))
        d16 = await worker.decide_batch(_batch(v16))
        # each batch was answered by its OWN estimator (marker = n_estimators)
        assert d8.probabilities[0][0] == 8
        assert d16.probabilities[0][0] == 16

    async def test_unprepared_version_is_rejected(self, worker):
        with pytest.raises(ModelUnavailable, match="not prepared"):
            await worker.decide_batch(_batch("ctx#ne32#t0.9"))
