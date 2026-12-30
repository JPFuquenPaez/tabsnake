"""FastAPI application (design §6 API surface + §4.10 streaming).

Endpoints:
- POST /api/v1/contexts                # Build context (examples → artifact)
- GET  /api/v1/contexts/{id}           # Size, balance, schema version
- POST /api/v1/sessions                # Start session (context, policy, boards, seed, rules)
- POST /api/v1/sessions/{id}/control  # pause / resume / step / speed / stop
- GET  /api/v1/sessions/{id}           # Live status
- WS   /api/v1/sessions/{id}/stream    # Coalesced frames + stats (WebSocket)
- GET  /api/v1/sessions/{id}/episodes  # Episode results
- GET  /api/v1/episodes/{id}/replay   # Tick-by-tick replay (applied moves)
- GET  /api/v1/episodes/{id}/explain   # SHAP artifacts for a tick
- GET  /api/v1/leaderboard             # Showdown comparison (fixed seed suites)
- POST /api/v1/contexts/{id}/calibration  # Reliability report
- GET  /api/v1/monitoring              # Runtime + SLO + counters
- GET  /metrics                        # Prometheus text
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .metrics import MetricsRegistry
from .orchestrator import GameOrchestrator
from .snake.context import (
    ContextBuilder,
    ContextBuildResult,
    generate_examples,
)
from .snake.encoder import N_FEATURES, SCHEMA_VERSION, encode_state
from .snake.explain import get_shap_values, shap_available
from .snake.inference import PINNED_CLASSIFIER_CKPT, PINNED_TABICL_VERSION, runtime_info
from .snake.policies import ALL_POLICIES
from .snake.rules import CANONICAL_MOVE_ORDER, MOVES, OPPOSITE, RulesConfig
from .snake.tabicl_runner import (
    SnakeInferenceWorker,
    parse_warm_context_version,
    run_model_call,
    warm_context_version,
)
from .storage.factory import build_storage
from .storage.jsonstore import ArtifactStore
from .storage.models import ContextRecord, SessionRecord, new_id, now_iso

settings = get_settings()


@asynccontextmanager
async def _lifespan(_: Any):
    """Startup: ensure the storage schema exists before serving.

    The Postgres adapter creates its tables here (idempotent) — create_schema()
    was previously never invoked, so every postgres-backed query failed until
    the tables were created out-of-band. The JSON store needs no migration
    (its files are created lazily), so only repos exposing create_schema run it.
    """
    create_schema = getattr(storage.repo, "create_schema", None)
    if create_schema is not None:
        await create_schema()
    yield


app = FastAPI(
    title="TabICL-Powered Snake — System One Game Decider",
    version="0.1.0",
    description="TabICL plays Snake by imitating a heuristic teacher over tabular board encodings.",
    lifespan=_lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# App state
storage = build_storage()
artifacts: ArtifactStore = storage.artifacts
worker = SnakeInferenceWorker(inference_timeout_s=settings.inference_timeout_s)
sessions: dict[str, GameOrchestrator] = {}
global_metrics = MetricsRegistry()  # app-level (per-session metrics live in orchestrators)
_context_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # context_id → (X, y)


# ---------------------------------------------------------------------------
# Contexts
# ---------------------------------------------------------------------------

async def _build_context_artifact(
    *,
    rules: RulesConfig,
    n_episodes: int,
    total_budget: int,
    max_class_share: float,
    seed: int,
) -> ContextRecord:
    """Generate teacher examples → build context → persist artifact + record.

    Runs in a thread executor (episode simulation is CPU-bound); the JSON
    store write happens after. Returns the ContextRecord (not yet saved).
    """
    loop = asyncio.get_running_loop()

    def _generate_and_build() -> tuple[ContextBuildResult, dict]:
        examples = generate_examples(rules, n_episodes=n_episodes, seed=seed)
        builder = ContextBuilder(total_budget=total_budget, max_class_share=max_class_share)
        return builder.build(examples), {}

    res, _ = await loop.run_in_executor(None, _generate_and_build)

    ctx_id = new_id()
    uri = artifacts.save_npz(
        f"contexts/{ctx_id}/context",
        X_context=res.X_context, y_context=res.y_context,
        holdout=res.holdout if res.holdout is not None else np.zeros((0, N_FEATURES)),
        holdout_y=res.holdout_y if res.holdout_y is not None else np.zeros(0, dtype=np.int64),
        calibration=res.calibration if res.calibration is not None else np.zeros((0, N_FEATURES)),
        calibration_y=res.calibration_y if res.calibration_y is not None else np.zeros(0, dtype=np.int64),
    )
    runtime = runtime_info()
    return ContextRecord(
        id=ctx_id,
        schema_version=res.schema_version,
        strategy=res.strategy,
        rules_config=rules.to_dict(),
        n_examples=res.n_examples,
        n_features=N_FEATURES,
        class_balance=res.class_balance,
        storage_uri=uri,
        built_at=now_iso(),
        warnings=res.warnings,
        aliases=res.aliases,
        partitions=res.partitions,
        holdout_size=len(res.holdout_y) if res.holdout_y is not None else 0,
        calibration_size=len(res.calibration_y) if res.calibration_y is not None else 0,
        tabicl_version=PINNED_TABICL_VERSION,
        checkpoint=PINNED_CLASSIFIER_CKPT,
        device=runtime["device"],
    )


@app.post("/api/v1/contexts")
async def build_context(
    n_episodes: int = Query(200, ge=20, le=2000),
    total_budget: int = Query(4000, ge=100, le=100_000),
    max_class_share: float = Query(0.4, ge=0.25, le=1.0),
    seed: int = Query(0, ge=0),
    width: int = Query(20, ge=5, le=50),
    height: int = Query(20, ge=5, le=50),
    step_limit: int = Query(500, ge=50, le=5000),
) -> dict:
    """Build a context: generate teacher episodes → assemble labeled rows → store artifact."""
    rules = RulesConfig(width=width, height=height, step_limit=step_limit)
    ctx = await _build_context_artifact(
        rules=rules, n_episodes=n_episodes, total_budget=total_budget,
        max_class_share=max_class_share, seed=seed,
    )
    await storage.repo.save_context(ctx)
    return {"context": ctx.to_dict()}


@app.get("/api/v1/contexts")
async def list_contexts() -> dict:
    return {"contexts": [c.to_dict() for c in await storage.repo.list_contexts()]}


@app.get("/api/v1/contexts/{ctx_id}")
async def get_context(ctx_id: str) -> dict:
    ctx = await storage.repo.get_context(ctx_id)
    if ctx is None:
        raise HTTPException(404, "context not found")
    return {"context": ctx.to_dict()}


@app.get("/api/v1/contexts/{ctx_id}/sample")
async def context_sample(ctx_id: str, n: int = Query(5, ge=1, le=20)) -> dict:
    """A few REAL rows from the context + the schema — what TabICL reads.

    Demo aid (design §4.10 'What am I looking at?'): the columns the model
    sees, real example values, and the teacher's label per row.
    """
    ctx = await storage.repo.get_context(ctx_id)
    if ctx is None:
        raise HTTPException(404, "context not found")
    if ctx.schema_version != SCHEMA_VERSION:
        raise HTTPException(409, "context schema version mismatch")
    data = artifacts.load_npz(ctx.storage_uri)
    X, y = data["X_context"], data["y_context"]
    from .snake.encoder import FEATURES_V1

    feats = list(FEATURES_V1)
    idx = np.linspace(0, len(X) - 1, min(n, len(X))).astype(int).tolist()
    rows = [
        {
            "features": {f: float(X[i, j]) for j, f in enumerate(feats)},
            "label": MOVES[int(y[i])],
        }
        for i in idx
    ]
    return {
        "context_id": ctx_id,
        "schema_version": ctx.schema_version,
        "n_examples": len(X),
        "feature_names": feats,
        "rows": rows,
    }


async def _load_context_arrays(ctx_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Load (X, y) for a context — cached in-process after first load."""
    if ctx_id in _context_cache:
        return _context_cache[ctx_id]
    ctx = await storage.repo.get_context(ctx_id)
    if ctx is None:
        raise HTTPException(404, "context not found")
    # Schema version integrity: a context built for schema v1 is rejected
    # against schema v2, never imputed (design §4.2).
    if ctx.schema_version != SCHEMA_VERSION:
        raise HTTPException(
            409, f"context schema {ctx.schema_version} != engine schema {SCHEMA_VERSION} — rebuild the context"
        )
    data = artifacts.load_npz(ctx.storage_uri)
    _context_cache[ctx_id] = (data["X_context"], data["y_context"])
    return data["X_context"], data["y_context"]


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

@app.post("/api/v1/sessions")
async def start_session(
    context_id: str = Query(...),
    policy: str = Query("assisted"),
    n_boards: int = Query(36, ge=1, le=36),
    ticks_per_second: float = Query(8.0, ge=0.5, le=20.0),
    abstention_threshold: float = Query(0.35, ge=0.05, le=0.95),
    seed: int | None = Query(None),
    label: str = Query(""),
    width: int = Query(20, ge=5, le=50),
    height: int = Query(20, ge=5, le=50),
    step_limit: int = Query(500, ge=50, le=5000),
    wrap: bool = Query(False),
    n_estimators: int = Query(8, ge=1, le=32),
    temperature: float = Query(0.9, ge=0.1, le=3.0),
) -> dict:
    """Start a session: prepare the warm context (KV cache), launch the tick loop."""
    if policy not in ALL_POLICIES + ("random", "teacher"):
        raise HTTPException(400, f"policy must be one of {ALL_POLICIES + ('random', 'teacher')}")
    if policy in ("random", "teacher"):
        raise HTTPException(
            400, "baseline policies run via the leaderboard endpoint, not live sessions"
        )
    ctx = await storage.repo.get_context(context_id)
    if ctx is None:
        raise HTTPException(404, "context not found")
    if ctx.schema_version != SCHEMA_VERSION:
        raise HTTPException(409, "context schema version mismatch — rebuild the context")

    rules = RulesConfig(width=width, height=height, step_limit=step_limit, wrap=wrap)

    # Rules coupling guard: the encoder's features and the teacher's labels
    # are functions of the rules (wrap geometry, walls, board size, step
    # limit). A context built under different rules must not drive a
    # session — the model would be reading features from a different game.
    # Legacy contexts (built before rules were recorded) cannot be checked
    # and pass through.
    recorded_rules = getattr(ctx, "rules_config", None) or {}
    if recorded_rules:
        session_rules = rules.to_dict()
        differing = sorted(k for k in recorded_rules if session_rules.get(k) != recorded_rules[k])
        if differing:
            raise HTTPException(
                409,
                f"context was built for different rules (differs in: {', '.join(differing)}) — "
                "rebuild the context for these session rules",
            )

    X, y = await _load_context_arrays(context_id)

    sess = SessionRecord(
        id=new_id(),
        context_id=context_id,
        policy=policy,
        n_boards=n_boards,
        ticks_per_second=ticks_per_second,
        rules_config=rules.to_dict(),
        seeds={"session": int(seed) if seed is not None else int(time.time()) % (2**31 - 1)},
        checkpoint_version=PINNED_CLASSIFIER_CKPT,
        schema_version=SCHEMA_VERSION,
        abstention_threshold=abstention_threshold,
        n_estimators=n_estimators,
        temperature=temperature,
        label=label or f"{policy} × {n_boards} boards",
    )

    # Warm the context: fit + KV cache OFF the tick path (design §4.5).
    # The registry key includes the inference config — two sessions on the
    # same context with different n_estimators/temperature must not share
    # (or overwrite) one warm estimator.
    warm_version = warm_context_version(context_id, n_estimators, temperature)
    try:
        await worker.prepare_context(
            X, y, warm_version,
            n_estimators=n_estimators, temperature=temperature, seed=sess.seeds["session"],
        )
    except Exception as exc:
        raise HTTPException(503, f"context preparation failed: {exc}") from exc

    orch = GameOrchestrator(
        session=sess, rules=rules, storage=storage, worker=worker,
        on_event=_broadcast_event,
    )
    sessions[sess.id] = orch
    await orch.start()
    return {"session": sess.to_dict()}


@app.get("/api/v1/sessions")
async def list_sessions() -> dict:
    out = []
    for sid, orch in sessions.items():
        out.append(await _session_status_payload(sid, orch))
    return {"sessions": out}


@app.get("/api/v1/sessions/{sess_id}")
async def get_session_status(sess_id: str) -> dict:
    orch = sessions.get(sess_id)
    if orch is None:
        # finished sessions may exist in storage
        stored = await storage.repo.get_session(sess_id)
        if stored is None:
            raise HTTPException(404, "session not found")
        return {"session": stored.to_dict(), "live": False}
    return await _session_status_payload(sess_id, orch)


async def _session_status_payload(sess_id: str, orch: GameOrchestrator) -> dict:
    sess = await storage.repo.get_session(sess_id)
    if sess is None:
        # Session records are first persisted at finish — a running session
        # has no stored row yet. Fall back to the orchestrator's in-memory
        # record so the list shows live sessions from tick 0 (with id,
        # label, policy) instead of a bare {live, state, metrics} blob.
        sess = orch.session
    payload = sess.to_dict() | {
        "live": True,
        "state": {
            "status": orch.state.status,
            "tick": orch.state.tick,
            "boards_alive": orch.state.boards_alive,
            "n_boards": orch.state.n_boards,
            "policy": orch.state.policy,
            "tps": orch.state.ticks_per_second,
            "actual_tps": round(orch.state.actual_tps, 2),
            "last_tick_latency_ms": orch.state.last_tick_latency_ms,
            "error": orch.state.error,
        },
        "metrics": orch.metrics.summary(),
    }
    return {"session": payload}


@app.post("/api/v1/sessions/{sess_id}/control")
async def control_session(sess_id: str, action: str = Query(...),
                          tps: float | None = Query(None),
                          threshold: float | None = Query(None)) -> dict:
    orch = sessions.get(sess_id)
    if orch is None:
        raise HTTPException(404, "session not found (live sessions only)")
    if action == "pause":
        await orch.pause()
    elif action == "resume":
        await orch.resume()
    elif action == "step":
        await orch.step_once()
    elif action == "speed":
        if tps is None:
            raise HTTPException(400, "speed requires tps")
        await orch.set_speed(tps)
    elif action == "abstention":
        # Live abstention threshold for assisted_abstention sessions. The
        # UI only shows the control for that policy; the backend clamps to
        # [0.05, 0.95] so a stray value can never disable abstention.
        if threshold is None:
            raise HTTPException(400, "abstention requires threshold")
        await orch.set_abstention(threshold)
    elif action == "stop":
        await orch.stop()
        sessions.pop(sess_id, None)
    else:
        raise HTTPException(400, "action must be pause|resume|step|speed|abstention|stop")
    return {
        "ok": True,
        "status": orch.state.status,
        "tps": orch.state.ticks_per_second,
        "abstention_threshold": orch.abstention_threshold,
    }


@app.get("/api/v1/sessions/{sess_id}/episodes")
async def session_episodes(sess_id: str) -> dict:
    eps = await storage.repo.episodes_for_session(sess_id)
    return {"episodes": [e.to_dict() for e in eps]}


@app.get("/api/v1/episodes/{composite_id}/replay")
async def episode_replay(composite_id: str) -> dict:
    """Tick-by-tick replay: applied moves re-run through the deterministic engine."""
    # composite_id = "<session_id>:<board_index>"
    try:
        sess_id, board_idx = composite_id.rsplit(":", 1)
        board_idx = int(board_idx)
    except ValueError:
        raise HTTPException(400, "episode id must be '<session_id>:<board_index>'")
    sess = await storage.repo.get_session(sess_id)
    if sess is None:
        raise HTTPException(404, "session not found")
    if not (0 <= board_idx < sess.n_boards):
        raise HTTPException(
            400, f"board index {board_idx} out of range (session has {sess.n_boards} boards)"
        )
    rules = RulesConfig.from_dict(sess.rules_config)
    # Replay the single board: extract that board's moves from applied_actions
    board_moves: list[str | None] = []
    for tick_map in sess.applied_actions:
        m = tick_map.get(str(board_idx))
        board_moves.append(m)
    # Join the board's RECORDED decisions (raw/masked probabilities, raw vs
    # applied move, mask/fallback flags) by tick — scrubbing a replay must
    # show why the model did what it did, not just the board. Keyed by tick:
    # a stale batch discarded mid-session leaves a gap, and a tick without
    # a record simply carries no decision (never a mislabeled one).
    decisions_by_tick = {
        d.tick: d.to_dict()
        for d in await storage.repo.decisions_for_session(sess_id, board_id=board_idx)
    }
    # Boards are fully independent (per-board seeded RNGs, per-board food),
    # so replaying the ONE board reproduces its episode exactly — without
    # the old GameEngine replay, which stepped EVERY board each tick
    # (forward-only for the others) and made loop termination depend on
    # boards the caller never asked about.
    from .snake.engine import Board
    from .snake.rules import derive_board_seed
    from .snake.teacher import teacher_move

    b = Board(rules, board_idx, derive_board_seed(int(sess.seeds.get("session", 0)), board_idx))
    ticks = []
    for i, mv in enumerate(board_moves):
        if not b.alive:
            break
        frame = b.frame()
        # The teacher is deterministic, so its move at this exact
        # reconstructed state is computed, not stored — every tick shows
        # what the expert would have done (disagreement at a glance).
        tm = teacher_move(rules, b)
        b.step(mv)
        tick_payload: dict = {
            "tick": i,
            "move": mv,
            "frame": frame,
            "teacher_move": tm,
        }
        if i in decisions_by_tick:
            tick_payload["decision"] = decisions_by_tick[i]
        ticks.append(tick_payload)
    final = b.frame()
    return {
        "episode_id": composite_id,
        "board_index": board_idx,
        "ticks": ticks,
        "final": final,
        "n_ticks": len(ticks),
    }


@app.get("/api/v1/episodes/{composite_id}/explain")
async def episode_explain(composite_id: str, tick: int = Query(0)) -> dict:
    """SHAP contributions for one tick's decision (design §4.9)."""
    try:
        sess_id, board_idx = composite_id.rsplit(":", 1)
        board_idx = int(board_idx)
    except ValueError:
        raise HTTPException(400, "episode id must be '<session_id>:<board_index>'")
    sess = await storage.repo.get_session(sess_id)
    if sess is None:
        raise HTTPException(404, "session not found")
    if not (0 <= board_idx < sess.n_boards):
        raise HTTPException(
            400, f"board index {board_idx} out of range (session has {sess.n_boards} boards)"
        )
    if tick < 0:
        raise HTTPException(400, "tick must be >= 0")
    decisions = await storage.repo.decisions_for_session(sess_id, board_id=board_idx)
    # Keyed by tick, NOT positional: a discarded stale batch leaves gaps in
    # the record list, and decisions[tick] would silently return ANOTHER
    # tick's decision — mislabeled attribution with no error at all.
    decisions_by_tick = {d.tick: d for d in decisions}
    d = decisions_by_tick.get(tick)
    if d is None:
        raise HTTPException(404, "no decisions recorded at that tick")
    warm = worker.registry.get(
        warm_context_version(sess.context_id, sess.n_estimators, sess.temperature)
    )
    if warm is None:
        raise HTTPException(409, "context not warm — start a session first")
    if not shap_available():
        raise HTTPException(503, "shap not installed — uv sync --group science")
    # reconstruct the state row for that tick from the replay (deterministic)
    rules = RulesConfig.from_dict(sess.rules_config)
    # Boards are independent — replaying the ONE board reproduces its state
    # exactly (the old GameEngine-based replay stepped every board each tick).
    from .snake.engine import Board
    from .snake.rules import derive_board_seed

    b = Board(rules, board_idx, derive_board_seed(int(sess.seeds.get("session", 0)), board_idx))
    for i, tick_map in enumerate(sess.applied_actions[:tick + 1]):
        if i == tick:
            break
        if not b.alive:
            break
        b.step(tick_map.get(str(board_idx)))
    if not b.alive:
        raise HTTPException(410, "board dead at that tick")
    # NOTE: this used to import a feats_row() that never existed in the
    # encoder — the endpoint 500'd on ImportError the moment anything got
    # past the (previously always-failing) shap availability guard, so no
    # run had ever reached here. encode_states is the real batch API.
    from .snake.encoder import encode_states

    X_rows, _ = encode_states(rules, [b])
    row = X_rows[0]
    try:
        sv = await run_model_call(
            get_shap_values, warm.estimator, np.asarray([row])
        )
    except Exception as exc:
        raise HTTPException(500, f"shap failed: {exc}") from exc
    return {"episode_id": composite_id, "tick": tick, "shap": sv, "decision": d.to_dict()}


# ---------------------------------------------------------------------------
# Leaderboard (Showdown) + calibration
# ---------------------------------------------------------------------------

@app.get("/api/v1/leaderboard")
async def leaderboard(seed_suite: int = Query(7, ge=0),
                     n_boards: int = Query(36, ge=1, le=36),
                     max_ticks: int = Query(200, ge=10, le=2000)) -> dict:
    """Showdown comparison across policies on a FIXED seed suite (design §1.4/§4.8).

    Baselines (random, majority, teacher) run here; TabICL policies run via
    live sessions, but we can also run quick TabICL evaluations over the
    suite using warm contexts when available. Same seeds across policies —
    the comparison is fair. Every warm context is evaluated under ITS OWN
    recorded rules (features and teacher labels are rules-dependent), with
    baselines run once per distinct rule set so each comparison stays
    apples-to-apples. Evaluation failures are collected into `errors`,
    never swallowed.
    """
    from .snake.engine import Board
    from .snake.teacher import teacher_move

    loop = asyncio.get_running_loop()
    errors: list[dict] = []
    rows: list[dict] = []

    def _board_seed(board_i: int) -> int:
        return (seed_suite * 1_000_003 + board_i * 7_919 + 42) % (2**31 - 1)

    def _add_totals(totals: dict, board: Board) -> None:
        totals["apples"] += board.apples_eaten
        totals["survival"] += board.tick
        if board.outcome in ("dead", "step_limit", "won"):
            totals[board.outcome] += 1
        elif board.alive:
            # still alive with no terminal outcome → the SUITE's max_ticks
            # cap ended the run, not the rules' step limit and not death
            totals["step_limit"] += 1
        else:  # defensive: dead without an outcome string
            totals["dead"] += 1

    def _row(policy: str, rules: RulesConfig, totals: dict,
             apples: list[int], survival: list[int], **extra: Any) -> dict:
        return {
            "policy": policy,
            "mean_apples": totals["apples"] / n_boards,
            "mean_survival": totals["survival"] / n_boards,
            # raw per-board scores so consumers can compute spread (CI, IQR)
            # instead of trusting a bare mean
            "apples_per_board": apples,
            "survival_per_board": survival,
            "outcomes": totals,
            "n_boards": n_boards,
            "seed_suite": seed_suite,
            "rules": {"width": rules.width, "height": rules.height, "wrap": rules.wrap},
            **extra,
        }

    def _run_baselines(rules: RulesConfig) -> list[dict]:
        import random as _r

        out = []
        for name, chooser in (
            ("random", lambda b, rng: rng.choice(
                [m for m in ("up", "down", "left", "right") if m != OPPOSITE[b.direction]]
            )),
            ("teacher", lambda b, rng: teacher_move(rules, b)),
        ):
            rng = _r.Random(seed_suite)
            totals = {"apples": 0, "survival": 0, "dead": 0, "step_limit": 0, "won": 0}
            apples: list[int] = []
            survival: list[int] = []
            for board_i in range(n_boards):
                b = Board(rules, board_i, _board_seed(board_i))
                while b.alive and b.tick < max_ticks:
                    b.step(chooser(b, rng))
                _add_totals(totals, b)
                apples.append(b.apples_eaten)
                survival.append(b.tick)
            out.append(_row(name, rules, totals, apples, survival))
        return out

    def _run_majority(rules: RulesConfig, move: str, ctx_id: str) -> dict:
        totals = {"apples": 0, "survival": 0, "dead": 0, "step_limit": 0, "won": 0}
        apples: list[int] = []
        survival: list[int] = []
        for board_i in range(n_boards):
            b = Board(rules, board_i, _board_seed(board_i))
            while b.alive and b.tick < max_ticks:
                b.step(move)
            _add_totals(totals, b)
            apples.append(b.apples_eaten)
            survival.append(b.tick)
        return _row(
            "majority", rules, totals, apples, survival,
            context_id=ctx_id,
            note=f"always plays '{move}' — the context's majority teacher label",
        )

    def _run_tabicl(policy: str, warm: Any, rules: RulesConfig, ctx_id: str) -> dict:
        from .snake.policies import apply_policy

        totals = {"apples": 0, "survival": 0, "dead": 0, "step_limit": 0, "won": 0}
        interventions = 0
        fallbacks = 0
        # Boards advance in LOCKSTEP with ONE batched predict per tick —
        # per-board single-row predicts overwhelmed the Metal shader
        # compiler (MPSLibrary assertion crash) and were ~n_boards× slower.
        boards = [Board(rules, i, _board_seed(i)) for i in range(n_boards)]
        classes = [str(c) for c in warm.estimator.classes_]
        feats = _feat_names()
        while any(b.alive and b.tick < max_ticks for b in boards):
            live = [b for b in boards if b.alive and b.tick < max_ticks]
            X = np.asarray([[encode_state(rules, b)[f] for f in feats] for b in live])
            probas = np.asarray(warm.estimator.predict_proba(X))
            for b, row in zip(live, probas):
                pmap = {m: float(row[j]) for j, m in enumerate(classes)}
                for m in ("up", "down", "left", "right"):
                    pmap.setdefault(m, 0.0)
                d = apply_policy(rules, b, pmap, policy)
                interventions += d.mask_intervened
                fallbacks += d.fallback_used
                b.step(d.applied_move)
        for b in boards:
            _add_totals(totals, b)
        return _row(
            policy, rules, totals,
            [b.apples_eaten for b in boards], [b.tick for b in boards],
            context_id=ctx_id,
            mask_interventions=interventions,
            fallbacks=fallbacks,
            note="mask interventions and fallbacks counted separately from raw skill",
        )

    warm_keys = list(worker.registry.keys())
    if not warm_keys:
        rows.extend(await loop.run_in_executor(None, _run_baselines, RulesConfig()))
        await storage.repo.save_leaderboard(rows)
        return {
            "leaderboard": rows, "seed_suite": seed_suite,
            "n_boards": n_boards, "errors": errors,
        }

    # Every warm context, each under its own recorded rules; baselines once
    # per distinct rule set.
    baseline_keys_run: set[str] = set()
    for warm_key in warm_keys:
        try:
            ctx_id, _, _ = parse_warm_context_version(warm_key)
        except ValueError as exc:
            errors.append({"source": "registry", "context": warm_key, "error": str(exc)})
            continue
        ctx = await storage.repo.get_context(ctx_id)
        if ctx is None:
            errors.append({
                "source": "context", "context": ctx_id,
                "error": "warm context is missing from storage",
            })
            continue
        recorded = getattr(ctx, "rules_config", None) or {}
        rules = RulesConfig.from_dict(recorded) if recorded else RulesConfig()
        rules_key = str(rules.to_dict())

        if rules_key not in baseline_keys_run:
            baseline_keys_run.add(rules_key)
            rows.extend(await loop.run_in_executor(None, _run_baselines, rules))

        balance = getattr(ctx, "class_balance", None) or {}
        if balance:
            majority_move = max(CANONICAL_MOVE_ORDER, key=lambda m: balance.get(m, 0))
            try:
                rows.append(
                    await loop.run_in_executor(None, _run_majority, rules, majority_move, ctx_id)
                )
            except Exception as exc:  # noqa: BLE001 — best-effort, but REPORTED
                errors.append({
                    "source": "majority", "context": ctx_id,
                    "error": f"{type(exc).__name__}: {exc}",
                })

        warm = worker.registry[warm_key]
        for policy_name in ALL_POLICIES:
            try:
                rows.append(await run_model_call(_run_tabicl, policy_name, warm, rules, ctx_id))
            except Exception as exc:  # noqa: BLE001 — best-effort, but REPORTED
                errors.append({
                    "source": "tabicl", "context": ctx_id, "policy": policy_name,
                    "error": f"{type(exc).__name__}: {exc}",
                })

    await storage.repo.save_leaderboard(rows)
    return {
        "leaderboard": rows, "seed_suite": seed_suite,
        "n_boards": n_boards, "errors": errors,
    }


def _feat_names() -> list[str]:
    from .snake.encoder import FEATURES_V1

    return list(FEATURES_V1)


@app.post("/api/v1/contexts/{ctx_id}/calibration")
async def calibration(
    ctx_id: str,
    n_estimators: int = Query(8, ge=1, le=32),
    temperature: float = Query(0.9, ge=0.1, le=3.0),
) -> dict:
    """Reliability report on held-out states (design §4.8 probability semantics).

    The probabilities estimate the TEACHER'S action label — the calibration
    target is teacher-label agreement, never survival (design §1.2, §7).
    n_estimators/temperature select which warm estimator (context × config)
    to calibrate; they must match a live session's config.
    """
    warm = worker.registry.get(
        warm_context_version(ctx_id, n_estimators, temperature)
    )
    if warm is None:
        raise HTTPException(
            409,
            f"no warm estimator for n_estimators={n_estimators}, "
            f"temperature={temperature} — start a session with that config first",
        )
    # calibration rows are stored in the artifact
    ctx = await storage.repo.get_context(ctx_id)
    if ctx is None:
        raise HTTPException(404, "context not found")
    data = artifacts.load_npz(ctx.storage_uri)
    Xcal = data.get("calibration")
    ycal = data.get("calibration_y")
    if Xcal is None or len(Xcal) == 0:
        raise HTTPException(404, "no calibration partition stored for this context")

    def _compute() -> dict:
        proba = np.asarray(warm.estimator.predict_proba(Xcal))
        order = [str(c) for c in warm.estimator.classes_]
        class_index = {c: i for i, c in enumerate(order)}
        preds = [order[i] for i in proba.argmax(axis=1)]
        true = [MOVES[i] for i in ycal]
        n = len(true)
        hits = [1.0 if p == t else 0.0 for p, t in zip(preds, true)]
        confs = [float(row.max()) for row in proba]

        # Reliability buckets by predicted confidence. bucket is the bin's
        # LOWER BOUND (floor(conf*10)); mean_confidence is the mean of the
        # confidences actually in that bin — not the label.
        buckets: dict[str, list[tuple[float, float]]] = {}
        for conf, hit in zip(confs, hits):
            bucket = f"{int(conf * 10) / 10:.1f}"
            buckets.setdefault(bucket, [])
            buckets[bucket].append((conf, hit))
        curve = [
            {
                "bucket": b,
                "mean_confidence": sum(c for c, _ in v) / len(v),
                "accuracy": sum(hit for _, hit in v) / len(v),
                "n": len(v),
            }
            for b, v in sorted(buckets.items())
        ]
        # ECE — the reliability curve collapsed to one number: the
        # confidence-weighted gap between claimed confidence and hit rate.
        ece = sum(
            (len(v) / n)
            * abs(
                sum(h for _, h in v) / len(v) - sum(c for c, _ in v) / len(v)
            )
            for v in buckets.values()
        )
        # Multiclass Brier + log-loss on the full probability rows (not just
        # the argmax): every class's probability is scored against the
        # teacher's one-hot label.
        true_idx = np.asarray([class_index[str(MOVES[y])] for y in ycal])
        one_hot = np.zeros_like(proba)
        one_hot[np.arange(n), true_idx] = 1.0
        brier = float(((proba - one_hot) ** 2).sum(axis=1).mean())
        p_true = np.clip(proba[np.arange(n), true_idx], 1e-12, None)
        log_loss = float(-np.log(p_true).mean())
        # Risk-coverage: if the agent abstained below a confidence cutoff,
        # how often would it be wrong when it DOES act? One point per 5%
        # coverage band, most-confident first — the abstention dial's
        # trade-off curve.
        desc = sorted(range(n), key=lambda i: confs[i], reverse=True)
        risk_coverage = []
        seen_k: set[int] = set()
        for step in range(1, 21):
            k = min(n, max(1, (step * n + 19) // 20))
            if k in seen_k:
                continue
            seen_k.add(k)
            risk_coverage.append(
                {
                    "coverage": k / n,
                    "risk": 1.0 - sum(hits[i] for i in desc[:k]) / k,
                    "threshold": confs[desc[k - 1]],
                }
            )
        acc = sum(hits) / n
        return {
            "accuracy_vs_teacher": acc,
            "reliability_curve": curve,
            "ece": ece,
            "brier": brier,
            "log_loss": log_loss,
            "risk_coverage": risk_coverage,
            "n": n,
        }

    report = await run_model_call(_compute)
    return {"context_id": ctx_id, "target": "teacher-label", **report}


# ---------------------------------------------------------------------------
# Monitoring + health + metrics
# ---------------------------------------------------------------------------

@app.get("/api/v1/monitoring")
async def monitoring() -> dict:
    sess_summaries = {sid: orch.metrics.summary() for sid, orch in sessions.items()}
    return {
        "runtime": runtime_info(),
        "worker": worker.status(),
        "sessions": sess_summaries,
        "global": global_metrics.summary(),
    }


@app.get("/metrics")
async def prometheus_metrics() -> Any:
    from fastapi.responses import PlainTextResponse

    parts = [global_metrics.prometheus()]
    for orch in sessions.values():
        parts.append(orch.metrics.prometheus())
    return PlainTextResponse("\n".join(parts), media_type="text/plain; version=0.0.4")


@app.get("/api/v1/health")
async def health() -> dict:
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "n_features": N_FEATURES,
        "contexts": len(await storage.repo.list_contexts()),
        "sessions": len(sessions),
    }


# ---------------------------------------------------------------------------
# WebSocket streaming (design §4.10) — coalesced frames
# ---------------------------------------------------------------------------


@dataclass
class _WSClient:
    """One socket's mailbox: the newest frame only (coalescing) plus an
    ordered queue for every other event (never dropped, never reordered)."""

    ws: WebSocket
    signal: asyncio.Event = field(default_factory=asyncio.Event)
    idle: asyncio.Event = field(default_factory=asyncio.Event)
    latest_frame: dict | None = None
    ordered: deque[dict] = field(default_factory=deque)
    task: asyncio.Task | None = None
    closed: bool = False


_ws_clients: dict[str, list[_WSClient]] = {}


def _ws_register(session_id: str, ws: WebSocket) -> _WSClient:
    """Subscribe a socket: register its mailbox and start its writer task."""
    client = _WSClient(ws=ws)
    client.idle.set()
    client.task = asyncio.create_task(_ws_writer(session_id, client))
    _ws_clients.setdefault(session_id, []).append(client)
    return client


def _ws_unregister(session_id: str, client: _WSClient) -> None:
    """Unsubscribe: wake + cancel the writer, drop it from the registry."""
    client.closed = True
    client.signal.set()  # wake the writer so it can observe `closed`
    clients = _ws_clients.get(session_id, [])
    if client in clients:
        clients.remove(client)
    # never cancel the task we are RUNNING on (the writer drops itself here
    # when its socket dies — it returns on its own)
    if (
        client.task is not None
        and not client.task.done()
        and client.task is not asyncio.current_task()
    ):
        client.task.cancel()


async def _ws_writer(session_id: str, client: _WSClient) -> None:
    """Drain one client's mailbox: ordered events first, then the newest
    frame. A frame arriving while one is in flight REPLACES any unsent one
    — a lagging client sees frame drops, never a stale frame queue, and it
    never delays the other clients (each socket has its own writer).
    Non-frame events are always delivered in order; simulation actions are
    never at risk regardless (they live in the engine + applied_actions)."""
    while not client.closed:
        await client.signal.wait()
        client.signal.clear()
        while not client.closed and (client.ordered or client.latest_frame is not None):
            if client.ordered:
                event = client.ordered.popleft()
            else:
                event = client.latest_frame
                client.latest_frame = None
            try:
                await asyncio.wait_for(client.ws.send_json(event), timeout=5.0)
            except Exception:  # noqa: BLE001 — dead/slow clients are dropped
                _ws_unregister(session_id, client)
                return
        client.idle.set()


def _broadcast_event(session_id: str, event: dict) -> None:
    """Fan out orchestrator events to subscribed WebSockets.

    Called on the event loop (the orchestrator is an asyncio task). Frame
    events COALESCE per client — only the newest unsent frame is kept when
    a client lags; every other event is queued in order and never dropped.
    Simulation actions are never dropped regardless (they live in the
    engine + applied_actions).
    """
    clients = _ws_clients.get(session_id, [])
    if not clients:
        return
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return  # not on the loop's thread — nothing can be scheduled here
    for client in clients:
        if client.closed:
            continue
        client.idle.clear()
        if event.get("type") == "frames":
            client.latest_frame = event
        else:
            client.ordered.append(event)
        client.signal.set()


@app.websocket("/api/v1/sessions/{sess_id}/stream")
async def session_stream(ws: WebSocket, sess_id: str) -> None:
    await ws.accept()
    orch = sessions.get(sess_id)
    if orch is None:
        await ws.send_json({"type": "error", "error": "session not found"})
        await ws.close()
        return
    client = _ws_register(sess_id, ws)
    try:
        # initial state snapshot
        await ws.send_json({
            "type": "snapshot",
            "state": {
                "status": orch.state.status, "tick": orch.state.tick,
                "boards_alive": orch.state.boards_alive, "n_boards": orch.state.n_boards,
                "policy": orch.state.policy, "tps": orch.state.ticks_per_second,
                "actual_tps": orch.state.actual_tps,
            },
            "frames": orch.state.last_frames or orch.engine.frames(),
            "decisions": orch.state.last_decisions,
            "metrics": orch.metrics.summary(),
        })
        while True:
            # receive pings/controls; also keeps the socket alive
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=30.0)
                if msg == "ping":
                    await ws.send_json({"type": "pong"})
            except TimeoutError:
                # send a coalesced latest-frame keepalive
                await ws.send_json({
                    "type": "keepalive",
                    "tick": orch.state.tick,
                    "status": orch.state.status,
                    "frames": orch.state.last_frames,
                    "decisions": orch.state.last_decisions,
                })
    except WebSocketDisconnect:
        pass
    finally:
        _ws_unregister(sess_id, client)
