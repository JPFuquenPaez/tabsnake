"""Leaderboard (showdown) regression tests — rule-set coupling, coverage
of every warm context, the majority baseline, and reported (not swallowed)
evaluation failures.

The endpoint runs with a fake warm registry and fake stored contexts: real
engine, real teacher, real encoder, real policies — only the estimator and
storage are faked.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend import app as app_module
from backend.snake.rules import MOVES, RulesConfig
from backend.snake.tabicl_runner import warm_context_version

CTX_SOLID = "ctx-solid"
CTX_WRAP = "ctx-wrap"
CTX_GHOST = "ctx-ghost"  # warm in the registry, missing from storage

RULES_SOLID = RulesConfig(width=5, height=11, step_limit=60)
RULES_WRAP = RulesConfig(width=5, height=11, step_limit=60, wrap=True)


class FakeEstimator:
    def __init__(self):
        self.classes_ = list(MOVES)

    def predict_proba(self, X):
        return np.full((len(X), len(MOVES)), 1.0 / len(MOVES))


class FakeRepo:
    def __init__(self):
        self.contexts = {
            CTX_SOLID: SimpleNamespace(
                rules_config=RULES_SOLID.to_dict(),
                class_balance={"up": 7, "down": 2, "left": 1, "right": 0},
            ),
            CTX_WRAP: SimpleNamespace(
                rules_config=RULES_WRAP.to_dict(),
                class_balance={"down": 1, "left": 5, "right": 2, "up": 0},
            ),
        }
        self.saved: list = []

    async def get_context(self, ctx_id):
        return self.contexts.get(ctx_id)

    async def save_leaderboard(self, rows):
        self.saved = rows


@pytest.fixture
async def api(monkeypatch):
    worker = SimpleNamespace(
        registry={
            warm_context_version(CTX_SOLID, 8, 0.9): SimpleNamespace(estimator=FakeEstimator()),
            warm_context_version(CTX_WRAP, 8, 0.9): SimpleNamespace(estimator=FakeEstimator()),
            warm_context_version(CTX_GHOST, 8, 0.9): SimpleNamespace(estimator=FakeEstimator()),
        }
    )
    repo = FakeRepo()
    monkeypatch.setattr(app_module, "worker", worker)
    monkeypatch.setattr(app_module, "storage", SimpleNamespace(repo=repo))
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield SimpleNamespace(client=client, repo=repo)


PARAMS = {"n_boards": 2, "max_ticks": 10, "seed_suite": 3}


class TestLeaderboard:
    async def test_every_warm_context_evaluated_under_its_own_rules(self, api):
        """Regression: only warm_ids[0] was evaluated, under hardcoded
        default rules — a wrap context was scored on solid walls. Every
        warm context must run under ITS recorded rules, with baselines once
        per distinct rule set."""
        resp = await api.client.get("/api/v1/leaderboard", params=PARAMS)
        assert resp.status_code == 200, resp.text
        rows = resp.json()["leaderboard"]

        by_rules: dict[str, set[str]] = {}
        for row in rows:
            tag = f"{row['rules']['width']}x{row['rules']['height']}wrap={row['rules']['wrap']}"
            by_rules.setdefault(tag, set()).add(row["policy"])

        expected = {"random", "teacher", "majority", "pure", "assisted", "assisted_abstention"}
        assert by_rules["5x11wrap=False"] >= expected
        assert by_rules["5x11wrap=True"] >= expected
        # baselines once per DISTINCT rule set, not once per context
        assert sum(1 for r in rows if r["policy"] == "random") == 2
        assert sum(1 for r in rows if r["policy"] == "teacher") == 2
        # the wrap rows come from the wrap context and vice versa
        wrap_tabicl = [r for r in rows if r["rules"]["wrap"] and r["policy"] == "pure"]
        assert [r["context_id"] for r in wrap_tabicl] == [CTX_WRAP]

    async def test_majority_plays_the_contexts_majority_label(self, api):
        resp = await api.client.get("/api/v1/leaderboard", params=PARAMS)
        assert resp.status_code == 200, resp.text
        majority = [r for r in resp.json()["leaderboard"] if r["policy"] == "majority"]
        notes = {r["note"] for r in majority}
        assert any("'up'" in n for n in notes)     # ctx-solid's majority label
        assert any("'left'" in n for n in notes)   # ctx-wrap's majority label

    async def test_failures_are_reported_not_swallowed(self, api):
        """Regression: `except Exception: continue` hid every TabICL
        evaluation failure. The ghost context (warm, missing from storage)
        must land in errors; the real contexts still get evaluated."""
        resp = await api.client.get("/api/v1/leaderboard", params=PARAMS)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        ghost_errors = [e for e in body["errors"] if e["context"] == CTX_GHOST]
        assert ghost_errors and "missing" in ghost_errors[0]["error"]
        # both real contexts still evaluated every TabICL policy
        assert sum(1 for r in body["leaderboard"] if r["policy"] == "pure") == 2

    async def test_rows_are_persisted_and_tagged(self, api):
        resp = await api.client.get("/api/v1/leaderboard", params=PARAMS)
        body = resp.json()
        assert body["leaderboard"] == api.repo.saved
        assert body["seed_suite"] == 3 and body["n_boards"] == 2
        for row in body["leaderboard"]:
            assert set(row["rules"]) == {"width", "height", "wrap"}

    async def test_no_warm_contexts_runs_default_rules_baselines(self, monkeypatch):
        monkeypatch.setattr(app_module, "worker", SimpleNamespace(registry={}))
        monkeypatch.setattr(
            app_module, "storage", SimpleNamespace(repo=FakeRepo())
        )
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/v1/leaderboard", params=PARAMS)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        policies = {r["policy"] for r in body["leaderboard"]}
        assert policies == {"random", "teacher"}
        assert body["errors"] == []
        assert all(r["rules"]["width"] == 20 for r in body["leaderboard"])

    async def test_rows_carry_per_board_distributions(self, api):
        """Each row must ship the raw per-board scores so consumers can
        compute spread (CI / IQR) instead of trusting a bare mean."""
        resp = await api.client.get("/api/v1/leaderboard", params=PARAMS)
        assert resp.status_code == 200, resp.text
        for row in resp.json()["leaderboard"]:
            assert len(row["apples_per_board"]) == 2  # n_boards
            assert len(row["survival_per_board"]) == 2
            assert abs(sum(row["apples_per_board"]) / 2 - row["mean_apples"]) < 1e-9
            assert abs(sum(row["survival_per_board"]) / 2 - row["mean_survival"]) < 1e-9

    async def test_suite_tick_cap_counts_as_step_limit_not_dead(self, api):
        """Regression: a board still alive when the suite's max_ticks cap
        ended its run was bucketed as dead — the teacher row read '36 dead'
        while surviving every board. Suite-capped boards must count as
        step_limit."""
        resp = await api.client.get("/api/v1/leaderboard", params=PARAMS)
        assert resp.status_code == 200, resp.text
        teacher = next(
            r for r in resp.json()["leaderboard"] if r["policy"] == "teacher"
        )
        capped = sum(1 for s in teacher["survival_per_board"] if s >= PARAMS["max_ticks"])
        assert teacher["outcomes"]["step_limit"] == capped
        assert teacher["outcomes"]["dead"] == 2 - capped - teacher["outcomes"]["won"]
