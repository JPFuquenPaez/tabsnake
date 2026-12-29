"""Orchestrator tick-metrics tests: one latency sample per tick.

Runs the REAL tick loop (engine, policies, pacing, metrics) with a
deterministic fake inference worker and in-memory storage.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.orchestrator import GameOrchestrator  # noqa: E402
from backend.snake.rules import MOVES, RulesConfig  # noqa: E402
from backend.snake.tabicl_runner import (  # noqa: E402
    BatchDecision,
    make_batch_identity,
)
from backend.storage.models import SessionRecord  # noqa: E402


class FakeWorker:
    """Deterministic uniform-probability stand-in for the inference worker."""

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
        self.saved_decisions = 0
        self.saved_sessions = 0
        self.saved_episodes = 0

    async def save_decisions(self, rows):
        self.saved_decisions += len(rows)

    async def save_session(self, s):
        self.saved_sessions += 1

    async def save_episodes(self, eps):
        self.saved_episodes += len(eps)


class FakeStorage:
    def __init__(self):
        self.repo = FakeRepo()


def _make_orchestrator(worker) -> GameOrchestrator:
    # default start_head=(2, 10) needs height >= 11
    rules = RulesConfig(width=5, height=11, step_limit=50)
    session = SessionRecord(
        id="sess-metrics",
        context_id="ctx",
        policy="pure",
        n_boards=1,
        ticks_per_second=20.0,
        rules_config=rules.to_dict(),
        seeds={"session": 7},
        abstention_threshold=0.35,
        n_estimators=8,
        temperature=0.9,
        label="metrics test",
    )
    return GameOrchestrator(
        session=session,
        rules=rules,
        storage=FakeStorage(),
        worker=worker,
        on_event=None,
    )


class TestTickMetrics:
    async def test_one_latency_sample_per_tick(self):
        """Regression: every tick pushed its total to tick_totals TWICE (once
        before serialize_ms was set — also skewing the SLO check — and once
        after), and the serialize phase was pushed twice (once as 0.0).
        There must be exactly one sample in tick_totals and in each phase
        buffer per tick."""
        orch = _make_orchestrator(FakeWorker())
        await orch.start()
        task = orch._task
        assert task is not None
        # the loop ends when the snake dies or the step limit is reached
        await asyncio.wait_for(asyncio.shield(task), timeout=5.0)

        ticks = orch.metrics.ticks_total
        assert ticks >= 1
        assert len(orch.metrics.tick_totals) == ticks
        for phase, buf in orch.metrics.tick_phases.items():
            assert len(buf) == ticks, (
                f"phase {phase!r}: {len(buf)} samples for {ticks} ticks"
            )
        # one decision row per board per tick, flushed once at finish
        assert orch.storage.repo.saved_decisions == ticks
