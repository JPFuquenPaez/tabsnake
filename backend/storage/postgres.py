"""PostgreSQL adapter (design §5) — config-gated, requires `postgres` extra.

Activated via SNAKE_STORAGE=postgres + SNAKE_DATABASE_URL. Implements the
same repository interface as JsonRepository (contexts, sessions, episodes,
tick decisions, leaderboard) against the design's ER schema, using
SQLAlchemy async. In the default local setup (no Docker), the JSON store
serves the app; this adapter is a config change away.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .models import ContextRecord, EpisodeRecord, SessionRecord, TickDecisionRecord

# Idempotent DDL (design §5, JSONB columns). Module-level so tests can assert
# the schema contract without a live server.
#
# episode_id is TEXT: the app's episode ids are the composite
# "<session_id>:<board_index>" the API parses (episodes/{id} endpoints) —
# not a UUID.
_SCHEMA_DDL = [
    """CREATE TABLE IF NOT EXISTS contexts (
        id UUID PRIMARY KEY,
        schema_version TEXT NOT NULL,
        strategy TEXT NOT NULL,
        rules_config JSONB,
        n_examples INT NOT NULL,
        n_features INT NOT NULL,
        class_balance JSONB NOT NULL,
        storage_uri TEXT NOT NULL,
        built_at TIMESTAMPTZ NOT NULL,
        warnings JSONB, aliases JSONB, partitions JSONB,
        holdout_size INT DEFAULT 0, calibration_size INT DEFAULT 0,
        metrics JSONB, tabicl_version TEXT, checkpoint TEXT, device TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS sessions (
        id UUID PRIMARY KEY,
        context_id UUID REFERENCES contexts(id),
        policy TEXT NOT NULL,
        n_boards INT NOT NULL,
        ticks_per_second FLOAT NOT NULL,
        rules_config JSONB NOT NULL,
        seeds JSONB,
        checkpoint_version TEXT,
        schema_version TEXT,
        applied_actions JSONB,
        started_at TIMESTAMPTZ,
        status TEXT,
        abstention_threshold FLOAT,
        n_estimators INT,
        temperature FLOAT,
        label TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS episodes (
        id UUID PRIMARY KEY,
        session_id UUID REFERENCES sessions(id) ON DELETE CASCADE,
        board_index INT NOT NULL,
        apples INT, survival_ticks INT, outcome TEXT, reason TEXT,
        finished_at TIMESTAMPTZ
    )""",
    """CREATE TABLE IF NOT EXISTS tick_decisions (
        id UUID PRIMARY KEY,
        episode_id TEXT, session_id UUID, tick INT, board_id INT,
        snapshot_id JSONB, raw_probabilities JSONB,
        masked_probabilities JSONB, raw_move TEXT, applied_move TEXT,
        mask_intervened BOOLEAN, fallback_used BOOLEAN, zero_mass BOOLEAN,
        tick_latency_ms FLOAT
    )""",
    """CREATE INDEX IF NOT EXISTS idx_decisions_session
       ON tick_decisions (session_id, tick)""",
    """CREATE TABLE IF NOT EXISTS leaderboard (
        policy TEXT PRIMARY KEY,
        mean_apples FLOAT,
        mean_survival FLOAT,
        n_sessions INT,
        detail JSONB
    )""",
]

# One tick-decision row. episode_id binds as TEXT (composite id, see above);
# session_id stays a UUID cast (SessionRecord ids are uuid4 strings).
_INSERT_DECISION_SQL = """INSERT INTO tick_decisions (id, episode_id, session_id, tick,
   board_id, snapshot_id, raw_probabilities, masked_probabilities,
   raw_move, applied_move, mask_intervened, fallback_used,
   zero_mass, tick_latency_ms)
   VALUES (CAST(:id AS UUID), :episode_id,
   CAST(:session_id AS UUID), :tick, :board_id,
   CAST(:snapshot_id AS JSONB), CAST(:raw_probabilities AS JSONB),
   CAST(:masked_probabilities AS JSONB), :raw_move, :applied_move,
   :mask_intervened, :fallback_used, :zero_mass, :tick_latency_ms)"""

_INSERT_LEADERBOARD_SQL = """INSERT INTO leaderboard (policy, mean_apples, mean_survival,
   n_sessions, detail) VALUES (:policy, :mean_apples, :mean_survival, :n_sessions,
   CAST(:detail AS JSONB))"""


def _leaderboard_params(row: dict) -> dict:
    """Bind params for one leaderboard row.

    The app's rows carry policy/mean_apples/mean_survival plus free-form keys
    (outcomes, seed_suite, …) and no n_sessions — it defaults to 1 (one
    evaluation run). `detail` stores the FULL row so load_leaderboard()
    returns exactly the shape the JSON store would.
    """
    return {
        "policy": row["policy"],
        "mean_apples": row["mean_apples"],
        "mean_survival": row["mean_survival"],
        "n_sessions": int(row.get("n_sessions", 1)),
        "detail": _json(row),
    }


def _row_from_leaderboard(row: Any) -> dict:
    """Rebuild the app's full leaderboard row from a table row (detail)."""
    m = dict(row._mapping)
    detail = m.get("detail")
    if isinstance(detail, str):
        detail = _json_loads(detail)
    if isinstance(detail, dict):
        return detail
    return {k: v for k, v in m.items() if k != "detail"}


class PostgresRepository:
    """Async SQLAlchemy repository for the design §5 schema.

    Lazy engine creation: importing sqlalchemy only when this adapter is
    actually selected keeps the default runtime dependency-free.
    """

    def __init__(self, database_url: str):
        self.database_url = database_url
        self._engine = None
        self._sessionmaker = None

    async def _ready(self):
        if self._engine is None:
            try:
                from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "postgres storage requires the [postgres] extra: "
                    "uv sync --extra postgres"
                ) from exc
            self._engine = create_async_engine(self.database_url, echo=False)
            self._sessionmaker = async_sessionmaker(self._engine, expire_on_commit=False)
        return self._sessionmaker

    async def create_schema(self) -> None:
        """Idempotent schema creation matching design §5 (JSONB columns)."""
        from sqlalchemy import text

        maker = await self._ready()
        async with maker() as session:
            for stmt in _SCHEMA_DDL:
                await session.execute(text(stmt))
            await session.commit()

    # -- contexts (mirror of JsonRepository interface) --------------------------
    async def save_context(self, ctx: ContextRecord) -> ContextRecord:
        from sqlalchemy import text

        maker = await self._ready()
        d = ctx.to_dict()
        async with maker() as session:
            await session.execute(
                text(
                    """INSERT INTO contexts (id, schema_version, strategy, rules_config,
                       n_examples, n_features, class_balance, storage_uri, built_at, warnings,
                       aliases, partitions, holdout_size, calibration_size, metrics,
                       tabicl_version, checkpoint, device)
                       VALUES (CAST(:id AS UUID), :schema_version, :strategy,
                       CAST(:rules_config AS JSONB), :n_examples,
                       :n_features, CAST(:class_balance AS JSONB), :storage_uri,
                       CAST(:built_at AS TIMESTAMPTZ), CAST(:warnings AS JSONB),
                       CAST(:aliases AS JSONB), CAST(:partitions AS JSONB), :holdout_size,
                       :calibration_size, CAST(:metrics AS JSONB), :tabicl_version,
                       :checkpoint, :device)
                       ON CONFLICT (id) DO NOTHING"""
                ),
                {
                    **d,
                    "rules_config": _json(d["rules_config"]),
                    "class_balance": _json(d["class_balance"]),
                    "warnings": _json(d["warnings"]),
                    "aliases": _json(d["aliases"]),
                    "partitions": _json(d["partitions"]),
                    "metrics": _json(d["metrics"]),
                },
            )
            await session.commit()
        return ctx

    async def get_context(self, ctx_id: str) -> ContextRecord | None:
        from sqlalchemy import text

        maker = await self._ready()
        async with maker() as session:
            row = (
                await session.execute(
                    text("SELECT * FROM contexts WHERE id = CAST(:id AS UUID)"),
                    {"id": ctx_id},
                )
            ).first()
        if row is None:
            return None
        return _row_to_context(row)

    async def list_contexts(self) -> list[ContextRecord]:
        from sqlalchemy import text

        maker = await self._ready()
        async with maker() as session:
            rows = (await session.execute(text("SELECT * FROM contexts ORDER BY built_at DESC"))).all()
        return [_row_to_context(r) for r in rows]

    # -- sessions -----------------------------------------------------------------
    async def save_session(self, sess: SessionRecord) -> SessionRecord:
        from sqlalchemy import text

        maker = await self._ready()
        d = sess.to_dict()
        async with maker() as session:
            await session.execute(
                text(
                    """INSERT INTO sessions (id, context_id, policy, n_boards,
                       ticks_per_second, rules_config, seeds, checkpoint_version,
                       schema_version, applied_actions, started_at, status,
                       abstention_threshold, n_estimators, temperature, label)
                       VALUES (CAST(:id AS UUID), CAST(:context_id AS UUID), :policy,
                       :n_boards, :ticks_per_second, CAST(:rules_config AS JSONB),
                       CAST(:seeds AS JSONB), :checkpoint_version, :schema_version,
                       CAST(:applied_actions AS JSONB), CAST(:started_at AS TIMESTAMPTZ),
                       :status, :abstention_threshold, :n_estimators, :temperature, :label)
                       ON CONFLICT (id) DO UPDATE SET status = EXCLUDED.status,
                       applied_actions = EXCLUDED.applied_actions,
                       ticks_per_second = EXCLUDED.ticks_per_second"""
                ),
                {
                    **d,
                    "rules_config": _json(d["rules_config"]),
                    "seeds": _json(d["seeds"]),
                    "applied_actions": _json(d["applied_actions"]),
                },
            )
            await session.commit()
        return sess

    async def get_session(self, sess_id: str) -> SessionRecord | None:
        from sqlalchemy import text

        maker = await self._ready()
        async with maker() as session:
            row = (
                await session.execute(
                    text("SELECT * FROM sessions WHERE id = CAST(:id AS UUID)"),
                    {"id": sess_id},
                )
            ).first()
        if row is None:
            return None
        return _row_to_session(row)

    async def list_sessions(self) -> list[SessionRecord]:
        from sqlalchemy import text

        maker = await self._ready()
        async with maker() as session:
            rows = (await session.execute(text("SELECT * FROM sessions ORDER BY started_at DESC"))).all()
        return [_row_to_session(r) for r in rows]

    # -- episodes / decisions / leaderboard -----------------------------------------
    async def save_episodes(self, eps: list[EpisodeRecord]) -> None:
        from sqlalchemy import text

        if not eps:
            return
        maker = await self._ready()
        async with maker() as session:
            for e in eps:
                d = e.to_dict()
                await session.execute(
                    text(
                        """INSERT INTO episodes (id, session_id, board_index, apples,
                           survival_ticks, outcome, reason, finished_at)
                           VALUES (CAST(:id AS UUID), CAST(:session_id AS UUID), :board_index,
                           :apples, :survival_ticks, :outcome, :reason,
                           CAST(:finished_at AS TIMESTAMPTZ))
                           ON CONFLICT (id) DO NOTHING"""
                    ),
                    d,
                )
            await session.commit()

    async def episodes_for_session(self, sess_id: str) -> list[EpisodeRecord]:
        from sqlalchemy import text

        maker = await self._ready()
        async with maker() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT * FROM episodes WHERE session_id = CAST(:id AS UUID) "
                        "ORDER BY board_index"
                    ),
                    {"id": sess_id},
                )
            ).all()
        return [EpisodeRecord.from_dict(dict(r._mapping)) for r in rows]

    async def save_decisions(self, records: list[TickDecisionRecord]) -> None:
        from sqlalchemy import text

        if not records:
            return
        maker = await self._ready()
        async with maker() as session:
            for r in records:
                d = r.to_dict()
                await session.execute(
                    text(_INSERT_DECISION_SQL),
                    {
                        **d,
                        "snapshot_id": _json(d["snapshot_id"]),
                        "raw_probabilities": _json(d["raw_probabilities"]),
                        "masked_probabilities": _json(d["masked_probabilities"]),
                    },
                )
            await session.commit()

    async def decisions_for_session(
        self, sess_id: str, board_id: int | None = None, limit: int | None = None
    ) -> list[TickDecisionRecord]:
        from sqlalchemy import text

        maker = await self._ready()
        q = "SELECT * FROM tick_decisions WHERE session_id = CAST(:id AS UUID)"
        params: dict[str, Any] = {"id": sess_id}
        if board_id is not None:
            q += " AND board_id = :board_id"
            params["board_id"] = board_id
        q += " ORDER BY tick"
        if limit is not None:
            q += " LIMIT :lim"
            params["lim"] = limit
        async with maker() as session:
            rows = (await session.execute(text(q), params)).all()
        return [_row_to_decision(r) for r in rows]

    # -- leaderboard -------------------------------------------------------------
    async def save_leaderboard(self, rows: list[dict]) -> None:
        from sqlalchemy import text

        maker = await self._ready()
        async with maker() as session:
            await session.execute(text("DELETE FROM leaderboard"))
            for r in rows:
                await session.execute(
                    text(_INSERT_LEADERBOARD_SQL), _leaderboard_params(r)
                )
            await session.commit()

    async def load_leaderboard(self) -> list[dict]:
        from sqlalchemy import text

        maker = await self._ready()
        async with maker() as session:
            rows = (await session.execute(text("SELECT * FROM leaderboard ORDER BY mean_apples DESC"))).all()
        return [_row_from_leaderboard(r) for r in rows]


# -- JSON helpers ----------------------------------------------------------------
def _json(v: Any) -> str:
    import json as _j

    return _j.dumps(v, default=str)


def _json_loads(v: str) -> Any:
    import json as _j

    return _j.loads(v)


def _row_to_context(row: Any) -> ContextRecord:
    import json as _j

    m = dict(row._mapping)
    for k in ("class_balance", "warnings", "aliases", "partitions", "metrics", "rules_config"):
        if isinstance(m.get(k), str):
            m[k] = _j.loads(m[k])
    return ContextRecord.from_dict(m)


def _row_to_session(row: Any) -> SessionRecord:
    import json as _j

    m = dict(row._mapping)
    for k in ("rules_config", "seeds", "applied_actions"):
        if isinstance(m.get(k), str):
            m[k] = _j.loads(m[k])
    return SessionRecord.from_dict(m)


def _row_to_decision(row: Any) -> TickDecisionRecord:
    import json as _j

    m = dict(row._mapping)
    for k in ("snapshot_id", "raw_probabilities", "masked_probabilities"):
        if isinstance(m.get(k), str):
            m[k] = _j.loads(m[k])
    return TickDecisionRecord.from_dict(m)
