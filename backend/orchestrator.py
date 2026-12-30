"""Game Orchestrator (design §4.7): the async tick loop.

    async def run_session(self, n_boards=36, ticks_per_second=8, policy="assisted"):
        engine = GameEngine(n_boards=n_boards, seed=self.seed)
        while engine.any_active() and not self.stop_requested:
            snapshot = engine.capture_snapshot()          # captured BEFORE inference
            states = engine.states(snapshot)              # encode live boards
            batch = self.make_batch(states, snapshot)
            result = await self.worker.decide_batch(batch)  # async, bounded
            # The worker ECHOES the batch identity; validate against the
            # CAPTURED snapshot before applying. Mismatches (restart, pause,
            # context change, board termination in between) are discarded —
            # a stale prediction is never applied.
            if not self.validates(result, snapshot, self.generation):
                continue
            moves = self.policy.apply(result, snapshot, policy=policy)
            frames, events = engine.step(moves, snapshot)  # CAPTURED snapshot
            self.metrics.record_tick(engine, result, moves, events)
            await self.ws.broadcast_coalesced(frames)
            await self.pace(ticks_per_second)             # slows on overrun

Session config is stored for reproducibility: rules config, per-board seeds,
applied actions, schema version, package/checkpoint versions, inference config.

Backpressure (design §4.5): one outstanding batch per session; on overrun the
simulation clock SLOWS (never skip transitions, never catch-up bursts).
"""
from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .config import get_settings
from .metrics import MetricsRegistry, TickPhaseTiming
from .snake.encoder import encode_states
from .snake.engine import GameEngine, Snapshot, SnapshotMismatch
from .snake.policies import (
    DEFAULT_ABSTENTION_THRESHOLD,
    POLICY_ASSISTED,
    apply_policy_batch,
)
from .snake.rules import MOVES, RulesConfig
from .snake.tabicl_runner import (
    BatchDecision,
    InferenceTimeout,
    ModelUnavailable,
    SnakeInferenceWorker,
    make_batch_identity,
    warm_context_version,
)
from .storage.factory import StorageBundle
from .storage.models import EpisodeRecord, SessionRecord, TickDecisionRecord


@dataclass
class SessionState:
    """Mutable session status (UI-facing)."""
    session_id: str
    status: str = "running"          # running | paused | finished | failed
    tick: int = 0
    boards_alive: int = 0
    n_boards: int = 0
    policy: str = POLICY_ASSISTED
    ticks_per_second: float = 8.0
    actual_tps: float = 0.0
    last_frames: list[dict] = field(default_factory=list)
    last_decisions: list[dict] = field(default_factory=list)
    last_tick_latency_ms: float | None = None
    error: str = ""


class GameOrchestrator:
    """One session's async tick loop (design §4.7)."""

    def __init__(
        self,
        *,
        session: SessionRecord,
        rules: RulesConfig,
        storage: StorageBundle,
        worker: SnakeInferenceWorker,
        on_event: Callable[[str, dict], None] | None = None,
    ):
        self.session = session
        self.rules = rules
        self.storage = storage
        self.worker = worker
        self.on_event = on_event  # callback(session_id, event dict)

        self.tps = float(session.ticks_per_second)
        self.policy = session.policy
        self.abstention_threshold = session.abstention_threshold or DEFAULT_ABSTENTION_THRESHOLD

        self.engine = GameEngine(rules, session_seed=_session_seed(session), n_boards=session.n_boards)
        self.metrics = MetricsRegistry(tick_budget_ms=1000.0 / self.tps)

        self.state = SessionState(
            session_id=session.id,
            n_boards=session.n_boards,
            policy=self.policy,
            ticks_per_second=self.tps,
        )
        self._stop = asyncio.Event()
        self._pause = asyncio.Event()  # set = paused
        self._step_once = asyncio.Event()
        self._decision_buffer: list[TickDecisionRecord] = []
        self._rng = random.Random(_session_seed(session))
        self._task: asyncio.Task | None = None
        self._speed_changed = asyncio.Event()

        # teacher fallback for assisted modes on inference timeout (design §4.5)
        self._fallback_reason = ""

    # -- lifecycle -----------------------------------------------------------
    async def start(self) -> None:
        if self._task is not None:
            return
        self._task = asyncio.create_task(self._run(), name=f"session-{self.session.id[:8]}")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=15)
            except TimeoutError:
                self._task.cancel()
                try:
                    await self._task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001, S110 — best-effort teardown
                    pass
            self._task = None
        await self._finish(final_status="stopped")

    async def pause(self) -> None:
        self.engine.bump_pause_epoch()
        self._pause.set()
        self.state.status = "paused"
        self._emit("paused", {"tick": self.state.tick})

    async def resume(self) -> None:
        self.engine.bump_pause_epoch()
        self._pause.clear()
        self.state.status = "running"
        self._emit("resumed", {"tick": self.state.tick})

    async def step_once(self) -> None:
        """Step-through mode: advance exactly one tick while paused."""
        self._step_once.set()

    async def set_speed(self, tps: float) -> None:
        s = get_settings()
        tps = max(s.min_tps, min(s.max_tps, float(tps)))
        self.tps = tps
        self.state.ticks_per_second = tps
        self.metrics.tick_budget_ms = 1000.0 / tps
        self._speed_changed.set()
        self._emit("speed_changed", {"tps": tps})

    async def set_abstention(self, threshold: float) -> None:
        """Live-adjust the abstention threshold (assisted_abstention policy).

        Applies from the next tick — the policy reads the orchestrator's
        current value every tick, so mid-session tuning is safe. The session
        record is updated too so replays and reports reflect what was in
        effect when the session ended.
        """
        threshold = max(0.05, min(0.95, float(threshold)))
        self.abstention_threshold = threshold
        self.session.abstention_threshold = threshold
        self._emit("abstention_changed", {"threshold": threshold})

    # -- the tick loop ---------------------------------------------------------
    async def _run(self) -> None:
        session = self.session
        started = time.perf_counter()
        ticks_done = 0
        try:
            while self.engine.any_active() and not self._stop.is_set():
                await self._wait_if_paused()
                if self._stop.is_set():
                    break

                # 1. Snapshot captured BEFORE inference (design §4.5).
                snapshot = self.engine.capture_snapshot()

                # 2. Encode live boards.
                t0 = time.perf_counter()
                live = self.engine.live_states()
                X, board_ids = encode_states(self.rules, live)
                t_encode = (time.perf_counter() - t0) * 1000
                # Named feature row per board — the exact data the model read
                # this tick (UI 'What am I looking at?' / focus view, §4.10).
                from .snake.encoder import FEATURES_V1

                row_feats = {
                    b.index: dict(zip(FEATURES_V1, X[i]))
                    for i, b in enumerate(live)
                }

                if not len(board_ids):
                    break

                # 3. Async batched inference, bounded; snapshot-matched.
                batch = {
                    "context_version": warm_context_version(
                        session.context_id, session.n_estimators, session.temperature
                    ),
                    "session_id": session.id,
                    "tick_id": snapshot.tick,
                    "generation": snapshot.generation,
                    "pause_epoch": snapshot.pause_epoch,
                    "board_ids": board_ids,
                    "state_rows": X,
                }
                t0 = time.perf_counter()
                decision, timing_infer = await self._decide(snapshot, batch)
                t_infer = timing_infer

                # 4. Validate echoed identity against the CAPTURED snapshot.
                expected = make_batch_identity(
                    session.id, snapshot.generation, snapshot.pause_epoch,
                    snapshot.tick, board_ids,
                )
                if decision.batch_identity != expected:
                    # stale prediction — never applied (design §4.5). An
                    # identity BUG (never-matching echoes) would otherwise
                    # look exactly like a hang: emit it so it's debuggable.
                    self._emit("decision_discarded", {
                        "tick": self.state.tick,
                        "reason": "batch identity mismatch",
                        "echoed": decision.batch_identity,
                        "expected": expected,
                    })
                    continue

                # 5. Apply policy (masks / abstention) — deterministic game logic.
                t0 = time.perf_counter()
                decisions = apply_policy_batch(
                    self.rules, live, decision.probabilities, decision.action_order,
                    self.policy, abstention_threshold=self.abstention_threshold,
                )
                t_mask = (time.perf_counter() - t0) * 1000

                moves = {d.board_id: d.applied_move for d in decisions}
                fallback_this_tick = any(d.fallback_used for d in decisions)

                # 6. Step the engine on the CAPTURED snapshot.
                t0 = time.perf_counter()
                try:
                    frames, _events = self.engine.step(moves, snapshot)
                except SnapshotMismatch:
                    continue  # raced with pause/restart — retry next loop
                t_sim = (time.perf_counter() - t0) * 1000

                # 7. Record decisions + emit frames, then record ONE tick
                #    sample covering the full tick path (encode → infer →
                #    mask → simulate → record/emit). The serialize phase is
                #    decision recording + frame fanout.
                t0 = time.perf_counter()
                self._record_tick(snapshot, decision, decisions)
                self._emit_frames(frames, decisions, row_feats)
                t_ser = (time.perf_counter() - t0) * 1000
                timing = TickPhaseTiming(
                    encode_ms=t_encode, infer_ms=t_infer, mask_ms=t_mask,
                    simulate_ms=t_sim, serialize_ms=t_ser,
                )
                violated = self.metrics.record_tick(
                    timing, batch_size=len(board_ids),
                    fallback=fallback_this_tick,
                    mask_interventions=sum(1 for d in decisions if d.mask_intervened),
                    zero_mass=any(d.mask_zero_mass for d in decisions),
                    infer_seconds=t_infer / 1000.0,
                )
                if violated:
                    # SLOW THE CLOCK on overrun — never skip transitions (§4.5).
                    self._emit("tick_overrun", {
                        "tick": self.state.tick,
                        "latency_ms": timing.total_ms,
                        "budget_ms": self.metrics.tick_budget_ms,
                    })

                # 8. Store applied moves for replay (design §5).
                session.applied_actions.append({str(k): v for k, v in moves.items()})

                ticks_done += 1
                self.state.tick = self.engine.tick_count
                self.state.boards_alive = sum(self.engine.alive_mask())
                self.state.last_tick_latency_ms = timing.total_ms

                # 9. Pace — slows on overrun, never bursts (design §4.5).
                await self._pace(ticks_done, started)

            # loop ended — all boards finished or stop requested
            if self.engine.any_active():
                self.state.status = "stopped"
            else:
                self.state.status = "finished"
        except Exception as exc:  # noqa: BLE001 — session-level failure recorded
            self.state.status = "failed"
            self.state.error = f"{type(exc).__name__}: {exc}"
            self._emit("session_failed", {"error": self.state.error})
        finally:
            await self._finish(final_status=self.state.status)

    async def _decide(self, snapshot: Snapshot, batch: dict) -> tuple[BatchDecision, float]:
        """Inference with timeout/fallback semantics (design §4.5).

        Assisted modes: teacher fallback on timeout (logged as fallback).
        Pure mode: PAUSE the session and record an inference failure — a
        teacher fallback there would be assisted play, not raw performance.
        """
        try:
            decision = await self.worker.decide_batch(batch)
            self._fallback_reason = ""
            return decision, decision.latency_ms
        except InferenceTimeout as exc:
            if self.policy == "pure":
                self._pause.set()
                self.state.status = "paused"
                self._emit("inference_failure", {
                    "error": str(exc),
                    "tick": self.state.tick,
                    "action": "session paused (pure-model mode: no teacher fallback)",
                })
                # Re-raise to pause the loop cleanly.
                raise
            # Assisted: teacher fallback, logged (never silent).
            t0 = time.perf_counter()
            from .snake.teacher import moves_for_boards

            boards = self.engine.live_states()
            moves = moves_for_boards(self.rules, boards)
            # One-hot teacher probabilities: rows = boards, cols = MOVES order.
            proba = np.zeros((len(boards), len(MOVES)))
            for i, b in enumerate(boards):
                proba[i, MOVES.index(moves[b.index])] = 1.0
            decision = BatchDecision(
                moves=[moves[b.index] for b in boards],
                probabilities=proba,
                action_order=list(MOVES),
                batch_identity=make_batch_identity(
                    self.session.id, snapshot.generation, snapshot.pause_epoch,
                    snapshot.tick, [b.index for b in boards],
                ),
                latency_ms=(time.perf_counter() - t0) * 1000,
                fallback_used=True,
                fallback_reason=f"teacher fallback: {exc}",
            )
            self._emit("teacher_fallback", {"tick": self.state.tick, "reason": str(exc)})
            return decision, decision.latency_ms
        except ModelUnavailable as exc:
            self.state.status = "failed"
            self._emit("session_failed", {"error": f"model unavailable: {exc}"})
            raise

    async def _wait_if_paused(self) -> None:
        while self._pause.is_set() and not self._stop.is_set():
            if self._step_once.is_set():
                self._step_once.clear()
                return
            await asyncio.sleep(0.05)

    async def _pace(self, ticks_done: int, started: float) -> None:
        """Pace to the target tps; slow the clock when the tick path overruns
        the budget (design §4.5: never skip, never burst)."""
        elapsed = time.perf_counter() - started
        target_time = ticks_done / self.tps
        wait = target_time - elapsed
        # chunked wait so speed changes / stop react quickly
        end = time.perf_counter() + max(0.0, wait)
        while time.perf_counter() < end:
            if self._stop.is_set() or self._speed_changed.is_set():
                self._speed_changed.clear()
                return
            await asyncio.sleep(min(0.02, max(0.0, end - time.perf_counter())))
        # actual tps for the UI
        if elapsed > 0:
            self.state.actual_tps = ticks_done / elapsed

    def _record_tick(self, snapshot: Snapshot, decision: BatchDecision,
                     decisions: list) -> None:
        for d in decisions:
            self._decision_buffer.append(
                TickDecisionRecord(
                    session_id=self.session.id,
                    episode_id=f"{self.session.id}:{d.board_id}",
                    tick=self.engine.tick_count - 1,
                    board_id=d.board_id,
                    snapshot_id={"tick": snapshot.tick, "generation": snapshot.generation},
                    raw_probabilities=d.raw_probabilities,
                    masked_probabilities=d.masked_probabilities,
                    raw_move=d.raw_move,
                    applied_move=d.applied_move,
                    mask_intervened=d.mask_intervened,
                    fallback_used=d.fallback_used,
                    zero_mass=d.mask_zero_mass,
                    tick_latency_ms=decision.latency_ms,
                )
            )
        # periodic flush keeps memory bounded; final flush on finish
        if len(self._decision_buffer) >= 500:
            self._flush_decisions()

    def _flush_decisions(self) -> None:
        if not self._decision_buffer:
            return
        buf, self._decision_buffer = self._decision_buffer, []
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.storage.repo.save_decisions(buf))
        except RuntimeError:  # no loop (tests) — write synchronously is fine
            asyncio.run(self.storage.repo.save_decisions(buf))

    def _emit_frames(
        self, frames: list[dict], decisions: list | None = None,
        row_feats: dict[int, dict[str, float]] | None = None,
    ) -> None:
        """Frames + compact per-board decisions (focus view §4.10).

        Probability semantics: teacher-label estimates, never survival odds
        (design §1.2) — the UI labels them accordingly. row_feats carries the
        exact encoded features the model read this tick (demo aid).
        """
        self.state.last_frames = frames
        self.state.last_decisions = [
            {
                "board_id": d.board_id,
                "raw_probabilities": d.raw_probabilities,
                "masked_probabilities": d.masked_probabilities,
                "raw_move": d.raw_move,
                "applied_move": d.applied_move,
                "mask_intervened": d.mask_intervened,
                "fallback_used": d.fallback_used,
                "abstained": d.abstained,
                "teacher_move": d.teacher_move,
                "features": (row_feats or {}).get(d.board_id),
            }
            for d in (decisions or [])
        ]
        self._emit("frames", {
            "frames": frames,
            "decisions": self.state.last_decisions,
            "tick": self.state.tick,
            "boards_alive": self.state.boards_alive,
            "last_tick_latency_ms": self.state.last_tick_latency_ms,
            "actual_tps": self.state.actual_tps,
        })

    def _emit(self, kind: str, payload: dict) -> None:
        if self.on_event is not None:
            try:
                self.on_event(self.session.id, {"type": kind, **payload})
            except Exception:  # noqa: BLE001, S110 — emitter failures never kill the loop
                pass

    async def _finish(self, final_status: str) -> None:
        self.state.status = final_status
        self.session.status = final_status
        # episodes for finished boards
        eps = [
            EpisodeRecord(
                session_id=self.session.id,
                board_index=b.index,
                apples=b.apples_eaten,
                survival_ticks=b.tick,
                outcome=b.outcome,
                reason=b.reason,
            )
            for b in self.engine.boards if not b.alive
        ]
        # live boards that never finished (stopped sessions): record as-is
        for b in self.engine.boards:
            if b.alive:
                eps.append(
                    EpisodeRecord(
                        session_id=self.session.id,
                        board_index=b.index,
                        apples=b.apples_eaten,
                        survival_ticks=b.tick,
                        outcome="stopped",
                        reason="session stopped while alive",
                    )
                )
        self._flush_decisions()
        try:
            await self.storage.repo.save_episodes(eps)
            await self.storage.repo.save_session(self.session)
        except Exception:  # noqa: BLE001, S110 — storage failure must not crash the loop
            pass
        self._emit("finished", {"status": final_status, "episodes": len(eps)})


def _session_seed(session: SessionRecord) -> int:
    seeds = session.seeds or {}
    if "session" in seeds:
        return int(seeds["session"])
    # stable fallback derived from the session id
    import hashlib

    h = int(hashlib.sha256(session.id.encode()).hexdigest()[:8], 16)
    return h % (2**31 - 1)
