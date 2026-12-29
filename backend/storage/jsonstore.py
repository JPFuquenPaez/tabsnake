"""Durable JSON repository + filesystem artifact store (default backend).

No Docker on the target machine, so the default storage backend is a
durable, atomic-write JSON store under data/storage/ with the same record
semantics as the design's PostgreSQL schema (§5). The Postgres adapter is a
config change away (SNAKE_STORAGE=postgres).
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import get_settings

from .models import ContextRecord, EpisodeRecord, SessionRecord, TickDecisionRecord


class JsonRepository:
    """Append-friendly JSON repositories per entity, atomic writes."""

    def __init__(self, root: str | None = None):
        s = get_settings()
        self.root = Path(root or os.path.join(s.data_dir, "storage"))
        self.root.mkdir(parents=True, exist_ok=True)
        self._paths = {
            "contexts": self.root / "contexts.json",
            "sessions": self.root / "sessions.json",
            "episodes": self.root / "episodes.json",
            "decisions": self.root / "decisions.json",
            "leaderboard": self.root / "leaderboard.json",
        }
        self._lock = asyncio.Lock()

    # -- generic JSON list persistence -----------------------------------------
    def _load(self, kind: str) -> list[dict]:
        p = self._paths[kind]
        if not p.exists():
            return []
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            return []

    def _save(self, kind: str, rows: list[dict]) -> None:
        p = self._paths[kind]
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, separators=(",", ":")))
        os.replace(tmp, p)  # atomic

    # -- contexts --------------------------------------------------------------
    async def save_context(self, ctx: ContextRecord) -> ContextRecord:
        async with self._lock:
            rows = self._load("contexts")
            rows = [r for r in rows if r["id"] != ctx.id] + [ctx.to_dict()]
            self._save("contexts", rows)
        return ctx

    async def get_context(self, ctx_id: str) -> ContextRecord | None:
        for r in self._load("contexts"):
            if r["id"] == ctx_id:
                return ContextRecord.from_dict(r)
        return None

    async def list_contexts(self) -> list[ContextRecord]:
        return [ContextRecord.from_dict(r) for r in self._load("contexts")]

    # -- sessions ---------------------------------------------------------------
    async def save_session(self, sess: SessionRecord) -> SessionRecord:
        async with self._lock:
            rows = self._load("sessions")
            rows = [r for r in rows if r["id"] != sess.id] + [sess.to_dict()]
            self._save("sessions", rows)
        return sess

    async def get_session(self, sess_id: str) -> SessionRecord | None:
        for r in self._load("sessions"):
            if r["id"] == sess_id:
                return SessionRecord.from_dict(r)
        return None

    async def list_sessions(self) -> list[SessionRecord]:
        return [SessionRecord.from_dict(r) for r in self._load("sessions")]

    # -- episodes ---------------------------------------------------------------
    async def save_episodes(self, eps: list[EpisodeRecord]) -> None:
        if not eps:
            return
        async with self._lock:
            rows = self._load("episodes")
            by_id = {r["id"]: r for r in rows}
            for e in eps:
                by_id[e.id] = e.to_dict()
            self._save("episodes", list(by_id.values()))

    async def episodes_for_session(self, sess_id: str) -> list[EpisodeRecord]:
        return [EpisodeRecord.from_dict(r) for r in self._load("episodes")
                if r.get("session_id") == sess_id]

    # -- tick decisions -----------------------------------------------------------
    async def save_decisions(self, records: list[TickDecisionRecord]) -> None:
        """Append tick decisions; compact flush at the end of a session keeps
        the file small while the session runs (ring buffers in memory)."""
        if not records:
            return
        async with self._lock:
            rows = self._load("decisions")
            rows.extend(r.to_dict() for r in records)
            # keep bounded: newest 200k decisions (replay uses applied_actions)
            if len(rows) > 200_000:
                rows = rows[-200_000:]
            self._save("decisions", rows)

    async def decisions_for_session(self, sess_id: str, board_id: int | None = None,
                                    limit: int | None = None) -> list[TickDecisionRecord]:
        out: list[TickDecisionRecord] = []
        for r in self._load("decisions"):
            if r.get("session_id") == sess_id and (
                board_id is None or r.get("board_id") == board_id
            ):
                out.append(TickDecisionRecord.from_dict(r))
        if limit is not None:
            out = out[-limit:]
        return out

    # -- leaderboard --------------------------------------------------------------
    async def save_leaderboard(self, rows: list[dict]) -> None:
        async with self._lock:
            self._save("leaderboard", rows)

    async def load_leaderboard(self) -> list[dict]:
        return self._load("leaderboard")


class ArtifactStore:
    """Filesystem artifact store (contexts, replays, SHAP JSON) — the object
    storage of design §5 on this machine."""

    def __init__(self, root: str | None = None):
        s = get_settings()
        self.root = Path(root or os.path.join(s.data_dir, "artifacts"))
        self.root.mkdir(parents=True, exist_ok=True)

    def _ensure_parent(self, rel: str) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save_npz(self, rel: str, **arrays: np.ndarray) -> str:
        p = self._ensure_parent(rel)
        np.savez_compressed(p.with_suffix(".npz"), **arrays)
        return str(p.with_suffix(".npz"))

    def load_npz(self, uri: str) -> dict[str, np.ndarray]:
        data = np.load(uri)
        return {k: data[k] for k in data.files}

    def save_json(self, rel: str, payload: Any) -> str:
        p = self._ensure_parent(rel)
        p.with_suffix(".json").write_text(json.dumps(payload))
        return str(p.with_suffix(".json"))

    def load_json(self, uri: str) -> Any:
        return json.loads(Path(uri).read_text())

    def exists(self, rel: str) -> bool:
        return (self.root / rel).exists()
