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

from backend import app as app_module  # noqa: E402
from backend.snake.engine import Board  # noqa: E402
from backend.snake.rules import RulesConfig, derive_board_seed  # noqa: E402
from backend.snake.teacher import teacher_move  # noqa: E402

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
    )


_SESS = _recorded_session()


class FakeRepo:
    async def get_session(self, sid):
        return _SESS if sid == SESS_ID else None

    async def decisions_for_session(self, sid, board_id=None):
        return []


@pytest.fixture
async def api(monkeypatch):
    monkeypatch.setattr(app_module, "storage", SimpleNamespace(repo=FakeRepo()))
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield SimpleNamespace(client=client)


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
