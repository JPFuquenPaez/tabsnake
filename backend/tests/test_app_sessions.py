"""API regression tests for POST /api/v1/sessions (design §4.5).

The app's module-level worker/storage/artifacts are replaced with fakes
(no model downloads, no disk writes). The orchestrator, engine, policies
and metrics are REAL — the tick loop runs against a deterministic fake
inference worker.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend import app as app_module
from backend.snake.encoder import N_FEATURES, SCHEMA_VERSION
from backend.snake.rules import MOVES, RulesConfig
from backend.snake.tabicl_runner import (
    BatchDecision,
    make_batch_identity,
    warm_context_version,
)

FAKE_CTX_ID = "ctx-test"


@dataclass
class FakeWorker:
    """Deterministic stand-in for SnakeInferenceWorker (records calls)."""

    prepare_calls: list[dict] = field(default_factory=list)

    async def prepare_context(
        self, X, y, context_version, *, n_estimators=8, temperature=0.9, seed=42
    ):
        self.prepare_calls.append(
            {
                "context_version": context_version,
                "n_estimators": n_estimators,
                "temperature": temperature,
                "seed": seed,
            }
        )
        return context_version

    async def decide_batch(self, batch):
        n = len(batch["board_ids"])
        return BatchDecision(
            moves=[MOVES[0]] * n,
            probabilities=np.full((n, len(MOVES)), 1.0 / len(MOVES)),
            action_order=list(MOVES),
            batch_identity=make_batch_identity(
                batch["session_id"],
                batch["generation"],
                batch["pause_epoch"],
                batch["tick_id"],
                batch["board_ids"],
            ),
            latency_ms=0.1,
        )


class FakeRepo:
    def __init__(self):
        self.contexts = {
            FAKE_CTX_ID: SimpleNamespace(
                schema_version=SCHEMA_VERSION, storage_uri="fake://ctx"
            )
        }
        self.saved_decisions = 0
        self.saved_sessions: list = []

    async def get_context(self, ctx_id):
        return self.contexts.get(ctx_id)

    async def get_session(self, sid):
        return None

    async def save_decisions(self, rows):
        self.saved_decisions += len(rows)

    async def save_episodes(self, eps):
        pass

    async def save_session(self, sess):
        self.saved_sessions.append(sess)


class FakeArtifacts:
    def load_npz(self, uri):
        # 8 context rows, all labeled MOVES[0] — enough for prepare_context
        return {
            "X_context": np.zeros((8, N_FEATURES), dtype=np.float64),
            "y_context": np.zeros(8, dtype=np.int64),
        }


class FakeStorage:
    def __init__(self):
        self.repo = FakeRepo()
        self.artifacts = FakeArtifacts()


@pytest.fixture
async def api(monkeypatch):
    """The real app with faked worker/storage/artifacts."""
    worker = FakeWorker()
    storage = FakeStorage()
    monkeypatch.setattr(app_module, "worker", worker)
    monkeypatch.setattr(app_module, "storage", storage)
    monkeypatch.setattr(app_module, "artifacts", storage.artifacts)
    monkeypatch.setattr(app_module, "_context_cache", {})
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        yield SimpleNamespace(client=client, worker=worker, repo=storage.repo)
    # Stop any sessions the test started. The loop may already have finished
    # (snake died); a second _finish is harmless with the fake storage.
    for orch in list(app_module.sessions.values()):
        await orch.stop()
    app_module.sessions.clear()


SESSION_PARAMS = {
    "context_id": FAKE_CTX_ID,
    "policy": "pure",
    "n_boards": 1,
    "ticks_per_second": 20.0,
    # RulesConfig default start_head=(2, 10) needs height >= 11
    "width": 5,
    "height": 11,
    "step_limit": 50,
}


class TestSessionCreation:
    async def test_context_prep_uses_the_session_seed(self, api):
        """Regression: prepare_context used to receive n_estimators as its
        seed (a copy-paste bug) — it must receive the SESSION seed."""
        resp = await api.client.post(
            "/api/v1/sessions", params={**SESSION_PARAMS, "seed": 1234}
        )
        assert resp.status_code == 200, resp.text
        sess = resp.json()["session"]
        assert sess["seeds"]["session"] == 1234
        assert len(api.worker.prepare_calls) == 1
        assert api.worker.prepare_calls[0]["seed"] == 1234

    async def test_two_configs_get_distinct_warm_versions(self, api):
        """Regression: the warm-estimator registry was keyed by context_id
        alone, so a second session with different inference settings would
        have overwritten the first session's estimator. The API must pass
        distinct context_versions per (context, config) pair."""
        r1 = await api.client.post(
            "/api/v1/sessions", params={**SESSION_PARAMS, "seed": 1, "n_estimators": 8}
        )
        r2 = await api.client.post(
            "/api/v1/sessions", params={**SESSION_PARAMS, "seed": 2, "n_estimators": 16}
        )
        assert r1.status_code == 200, r1.text
        assert r2.status_code == 200, r2.text
        versions = [c["context_version"] for c in api.worker.prepare_calls]
        assert versions == [
            warm_context_version(FAKE_CTX_ID, 8, 0.9),
            warm_context_version(FAKE_CTX_ID, 16, 0.9),
        ]


class TestRulesCoupling:
    """A context's features and labels are functions of the rules — the
    wrap-mismatch guard (design §4.2 rules contract)."""

    async def test_session_rejects_a_context_built_for_other_rules(self, api):
        """Regression: a context built under one rule set could drive a
        session under another (wrap vs solid walls, board size, step
        limit) — the model would read features from a different game."""
        api.repo.contexts[FAKE_CTX_ID].rules_config = RulesConfig(
            width=5, height=11, step_limit=50
        ).to_dict()
        resp = await api.client.post("/api/v1/sessions", params={**SESSION_PARAMS, "wrap": True})
        assert resp.status_code == 409, resp.text
        assert "different rules" in resp.json()["detail"]
        assert "wrap" in resp.json()["detail"]

    async def test_matching_rules_are_accepted(self, api):
        api.repo.contexts[FAKE_CTX_ID].rules_config = RulesConfig(
            width=5, height=11, step_limit=50
        ).to_dict()
        resp = await api.client.post("/api/v1/sessions", params=SESSION_PARAMS)
        assert resp.status_code == 200, resp.text

    async def test_legacy_context_without_recorded_rules_still_works(self, api):
        """Contexts built before rules were recorded cannot be checked —
        they must pass through (the fake context has no rules_config)."""
        resp = await api.client.post("/api/v1/sessions", params=SESSION_PARAMS)
        assert resp.status_code == 200, resp.text


class TestContextBuild:
    async def test_built_contexts_record_their_rules(self, monkeypatch):
        """Regression: ContextRecord never stored the rules it was built
        under, so no later check could detect a rules mismatch."""
        from types import SimpleNamespace as _NS

        class _FakeArtifacts:
            def save_npz(self, rel, **arrays):
                return f"fake://{rel}"

        monkeypatch.setattr(app_module, "artifacts", _FakeArtifacts())
        rules = RulesConfig(width=5, height=11, start_head=(2, 2), step_limit=40)
        ctx = await app_module._build_context_artifact(
            rules=rules, n_episodes=20, total_budget=120, max_class_share=0.4, seed=7,
        )
        assert ctx.rules_config == rules.to_dict()
        # and the record round-trips through to_dict/from_dict
        assert _NS(**ctx.to_dict()).rules_config == rules.to_dict()


class TestSessionListing:
    """GET /sessions — live sessions must be listable with their record.

    Session rows are first written at finish; before that the only source
    of truth is the orchestrator's in-memory record. The list payload used
    to send a bare {live, state, metrics} blob for them — no id, no label,
    no policy — so the rail rendered blank items with undefined keys.
    FakeRepo.get_session() returns None unconditionally, which is exactly
    the never-finished-yet case."""

    async def test_live_session_carries_its_record_fields(self, api):
        r = await api.client.post("/api/v1/sessions", params=SESSION_PARAMS)
        assert r.status_code == 200, r.text
        sid = r.json()["session"]["id"]

        resp = await api.client.get("/api/v1/sessions")
        assert resp.status_code == 200, resp.text
        entries = {
            e["session"]["id"]: e["session"] for e in resp.json()["sessions"]
        }
        assert sid in entries, "live session missing from the list"
        entry = entries[sid]
        assert entry["policy"] == "pure"
        assert entry["label"] == "pure × 1 boards"
        assert entry["n_boards"] == 1
        # the UI's live marker: inside the session object (the single-session
        # finished endpoint puts it beside — both shapes unwrap to the flag)
        assert entry["live"] is True
        assert entry["state"]["status"] in ("running", "paused", "finished")


class TestAbstentionControl:
    """POST /control action=abstention — live threshold tuning (design §4.8:
    the abstention threshold is a policy dial, not a build-time constant)."""

    async def test_threshold_applies_to_the_live_session(self, api):
        r = await api.client.post(
            "/api/v1/sessions",
            params={
                **SESSION_PARAMS,
                "policy": "assisted_abstention",
                "abstention_threshold": 0.35,
            },
        )
        assert r.status_code == 200, r.text
        sid = r.json()["session"]["id"]

        resp = await api.client.post(
            f"/api/v1/sessions/{sid}/control",
            params={"action": "abstention", "threshold": 0.6},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["ok"] is True
        assert body["abstention_threshold"] == pytest.approx(0.6)
        # the live orchestrator (what the policy reads each tick) carries it,
        # and so does the session record (what reports/replays will show)
        orch = app_module.sessions[sid]
        assert orch.abstention_threshold == pytest.approx(0.6)
        assert orch.session.abstention_threshold == pytest.approx(0.6)

    async def test_threshold_is_clamped_not_rejected(self, api):
        """A stray value must never silently disable abstention (1.0 would),
        so the backend clamps to [0.05, 0.95] like the create endpoint."""
        r = await api.client.post(
            "/api/v1/sessions",
            params={**SESSION_PARAMS, "policy": "assisted_abstention"},
        )
        assert r.status_code == 200, r.text
        sid = r.json()["session"]["id"]

        resp = await api.client.post(
            f"/api/v1/sessions/{sid}/control",
            params={"action": "abstention", "threshold": 0.01},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["abstention_threshold"] == pytest.approx(0.05)

        resp = await api.client.post(
            f"/api/v1/sessions/{sid}/control",
            params={"action": "abstention", "threshold": 3.0},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["abstention_threshold"] == pytest.approx(0.95)

    async def test_missing_threshold_is_a_400(self, api):
        r = await api.client.post(
            "/api/v1/sessions",
            params={**SESSION_PARAMS, "policy": "assisted_abstention"},
        )
        assert r.status_code == 200, r.text
        sid = r.json()["session"]["id"]

        resp = await api.client.post(
            f"/api/v1/sessions/{sid}/control", params={"action": "abstention"}
        )
        assert resp.status_code == 400, resp.text
        assert "threshold" in resp.json()["detail"]
