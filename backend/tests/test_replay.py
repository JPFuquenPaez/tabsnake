"""Episode replay/explain regression tests.

Replay must reproduce ONE board's episode exactly. The boards of a session
are independent (per-board seeded RNGs, per-board food), and the old
GameEngine-based replay stepped EVERY board each tick — forward-only for
the others — wasted work that also made replay termination depend on
boards the caller never asked about. Out-of-range board indices used to
raise IndexError (an unhandled 500).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend import app as app_module
from backend.snake.engine import Board
from backend.snake.rules import RulesConfig, derive_board_seed
from backend.snake.teacher import teacher_move
from backend.storage.models import TickDecisionRecord

SEED = 4242
SESS_ID = "sess-replay"
RULES = RulesConfig(width=5, height=11, step_limit=60)  # default start_head (2, 10)


def _recorded_session() -> SimpleNamespace:
    """A recorded session: board 0 plays 'up' into the top wall (dies at
    tick 11), board 1 plays the teacher (outlives the whole session)."""
    b0 = Board(RULES, 0, derive_board_seed(SEED, 0))
    b1 = Board(RULES, 1, derive_board_seed(SEED, 1))
    applied: list[dict] = []
    while any(b.alive for b in (b0, b1)):
        tick_map: dict[str, str] = {}
        if b0.alive:
            tick_map["0"] = "up"
        if b1.alive:
            tick_map["1"] = teacher_move(RULES, b1)
        if b0.alive:
            b0.step(tick_map["0"])
        if b1.alive:
            b1.step(tick_map["1"])
        applied.append(tick_map)
    return SimpleNamespace(
        rules_config=RULES.to_dict(),
        seeds={"session": SEED},
        n_boards=2,
        applied_actions=applied,
        # explain tests that FIND a decision proceed to the warm-registry
        # lookup (409 context not warm) — these three fields drive it.
        context_id="ctx-replay",
        n_estimators=8,
        temperature=0.9,
    )


_SESS = _recorded_session()


class FakeRepo:
    def __init__(self):
        self.decisions: list[TickDecisionRecord] = []

    async def get_session(self, sid):
        return _SESS if sid == SESS_ID else None

    async def decisions_for_session(self, sid, board_id=None):
        if board_id is None:
            return list(self.decisions)
        return [d for d in self.decisions if d.board_id == board_id]


def _decision(board: int, tick: int, raw: str = "up", applied: str | None = None) -> TickDecisionRecord:
    """A stored decision: the raw model move plus the applied (post-mask)
    move when the safety mask intervened."""
    return TickDecisionRecord(
        session_id=SESS_ID,
        episode_id=f"{SESS_ID}:{board}",
        tick=tick,
        board_id=board,
        raw_probabilities={"up": 0.7, "down": 0.1, "left": 0.1, "right": 0.1},
        masked_probabilities={"up": 0.0, "down": 0.1, "left": 0.1, "right": 0.8}
        if applied == "right"
        else {"up": 0.7, "down": 0.1, "left": 0.1, "right": 0.1},
        raw_move=raw,
        applied_move=applied or raw,
        mask_intervened=applied is not None and applied != raw,
    )


@pytest.fixture
async def api(monkeypatch):
    repo = FakeRepo()
    monkeypatch.setattr(app_module, "storage", SimpleNamespace(repo=repo))
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield SimpleNamespace(client=client, repo=repo)


class TestEpisodeReplay:
    async def test_replay_reproduces_the_board_exactly(self, api):
        """The replayed ticks/final must equal a direct single-board
        simulation of the recorded moves — only the requested board, no
        other boards' state involved."""
        board = 1
        resp = await api.client.get(f"/api/v1/episodes/{SESS_ID}:{board}/replay")
        assert resp.status_code == 200, resp.text
        body = resp.json()

        direct = Board(RULES, board, derive_board_seed(SEED, board))
        expected: list[dict] = []
        for tick_map in _SESS.applied_actions:
            if not direct.alive:
                break
            expected.append(direct.frame())
            direct.step(tick_map.get(str(board)))

        assert body["board_index"] == board
        assert body["n_ticks"] == len(expected)
        assert [t["frame"] for t in body["ticks"]] == expected
        assert body["final"] == direct.frame()
        assert all(t["frame"]["id"] == board for t in body["ticks"])

    async def test_replay_of_an_early_death_is_independent(self, api):
        """Board 0 dies at its own tick 11 — its replay must stop there,
        even though board 1 keeps the session (and applied_actions) going."""
        board = 0
        direct = Board(RULES, board, derive_board_seed(SEED, board))
        ticks_alive = 0
        for tick_map in _SESS.applied_actions:
            if not direct.alive:
                break
            ticks_alive += 1
            direct.step(tick_map.get(str(board)))
        assert ticks_alive < len(_SESS.applied_actions), "board 0 must die before the session ends"

        resp = await api.client.get(f"/api/v1/episodes/{SESS_ID}:{board}/replay")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["n_ticks"] == ticks_alive
        assert body["final"]["alive"] is False

    async def test_out_of_range_board_index_is_a_400(self, api):
        """Regression: eng.boards[board_idx] IndexError → unhandled 500."""
        resp = await api.client.get(f"/api/v1/episodes/{SESS_ID}:5/replay")
        assert resp.status_code == 400, resp.text
        assert "out of range" in resp.json()["detail"]

    async def test_negative_board_index_is_a_400(self, api):
        resp = await api.client.get(f"/api/v1/episodes/{SESS_ID}:-1/replay")
        assert resp.status_code == 400, resp.text

    async def test_malformed_composite_id_is_a_400(self, api):
        resp = await api.client.get("/api/v1/episodes/not-a-composite-id/replay")
        assert resp.status_code == 400

    async def test_unknown_session_is_a_404(self, api):
        resp = await api.client.get("/api/v1/episodes/sess-nope:0/replay")
        assert resp.status_code == 404

    async def test_replay_joins_decisions_and_teacher_move(self, api):
        """Regression: the replay response carried only frames + moves — the
        recorded probabilities and mask/fallback flags sat in storage, never
        surfaced. Scrubbing must show WHY the model did what it did, plus
        what the deterministic teacher would have done at that state."""
        board = 1
        # ticks 0 and 2 recorded — tick 1 is a GAP (a stale batch discarded
        # mid-session leaves no record); tick 2 is a mask intervention.
        api.repo.decisions = [
            _decision(board, 0),
            _decision(board, 2, raw="up", applied="right"),
        ]
        resp = await api.client.get(f"/api/v1/episodes/{SESS_ID}:{board}/replay")
        assert resp.status_code == 200, resp.text
        ticks = resp.json()["ticks"]

        assert ticks[0]["decision"]["raw_probabilities"]["up"] == 0.7
        assert ticks[0]["decision"]["tick"] == 0
        # the gap carries NO decision — keyed by tick, never a neighbor's
        assert "decision" not in ticks[1]
        assert ticks[2]["decision"]["mask_intervened"] is True
        assert ticks[2]["decision"]["raw_move"] == "up"
        assert ticks[2]["decision"]["applied_move"] == "right"
        # a tick past the last stored decision carries no decision key
        assert "decision" not in ticks[5]
        # every tick carries the teacher's move at that exact state
        assert all(t["teacher_move"] in ("up", "down", "left", "right") for t in ticks)
        direct = Board(RULES, board, derive_board_seed(SEED, board))
        assert ticks[0]["teacher_move"] == teacher_move(RULES, direct)


class TestEpisodeExplain:
    async def test_out_of_range_board_index_is_a_400(self, api):
        """Regression: the explain replay indexed eng.boards[board_idx]
        unchecked — out-of-range ids crashed (old code surfaced a confusing
        404 'no decisions' first)."""
        resp = await api.client.get(f"/api/v1/episodes/{SESS_ID}:7/explain?tick=0")
        assert resp.status_code == 400, resp.text
        assert "out of range" in resp.json()["detail"]

    async def test_malformed_composite_id_is_a_400(self, api):
        resp = await api.client.get("/api/v1/episodes/nope:abc/explain?tick=0")
        assert resp.status_code == 400

    async def test_gap_tick_is_a_404_not_the_wrong_tick_s_record(self, api):
        """Regression: the decision lookup was POSITIONAL — with a gap in
        the records (a stale batch discarded mid-session), decisions[tick]
        silently returned ANOTHER tick's decision: mislabeled SHAP
        attribution with no error at all."""
        board = 1
        api.repo.decisions = [_decision(board, 0), _decision(board, 2)]
        # tick 1 has no record → a clean 404 (never a mislabeled 200)
        resp = await api.client.get(f"/api/v1/episodes/{SESS_ID}:{board}/explain?tick=1")
        assert resp.status_code == 404, resp.text
        assert "no decisions" in resp.json()["detail"]
        # tick 2 IS recorded → the lookup succeeds and the request proceeds
        # to the warm-context check (this session has no warm context)
        resp = await api.client.get(f"/api/v1/episodes/{SESS_ID}:{board}/explain?tick=2")
        assert resp.status_code == 409, resp.text
        assert "warm" in resp.json()["detail"]

    async def test_negative_tick_is_a_400(self, api):
        resp = await api.client.get(f"/api/v1/episodes/{SESS_ID}:1/explain?tick=-1")
        assert resp.status_code == 400, resp.text
        assert "tick" in resp.json()["detail"]

    async def test_explain_encodes_the_replayed_state(self, api, monkeypatch):
        """Regression: the endpoint imported feats_row from the encoder —
        a function that NEVER existed. Nothing ever reached that line
        (the shap guard 503'd first in every environment), so the
        ImportError only surfaced in the first live run. This exercises
        the real state-encoding path: encode_states on the replayed board
        → exactly one 35-feature row handed to the model call."""
        board = 1
        api.repo.decisions = [_decision(board, 0)]
        fake_warm = SimpleNamespace(estimator=object())
        monkeypatch.setattr(
            app_module.worker, "registry",
            SimpleNamespace(get=lambda key, default=None: fake_warm),
        )
        monkeypatch.setattr(app_module, "shap_available", lambda: True)
        seen: dict = {}

        def fake_shap(estimator, X_sample):
            seen["shape"] = tuple(X_sample.shape)
            return {"feature_names": [], "classes": [], "values": [], "base_values": None}

        async def fake_run(fn, *args):
            return fn(*args)

        monkeypatch.setattr(app_module, "get_shap_values", fake_shap)
        monkeypatch.setattr(app_module, "run_model_call", fake_run)

        resp = await api.client.get(f"/api/v1/episodes/{SESS_ID}:{board}/explain?tick=0")
        assert resp.status_code == 200, resp.text
        assert seen["shape"] == (1, 35)  # the real encoder ran, one state row
        assert resp.json()["decision"]["tick"] == 0
