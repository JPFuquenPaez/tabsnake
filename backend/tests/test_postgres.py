"""Postgres adapter contract tests (no live server required).

The DDL and bind-param shapes are module-level contracts: these tests pin
them so the adapter cannot silently drift from what the app actually
writes (composite episode ids, leaderboard rows) again.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.storage.postgres import (  # noqa: E402
    _INSERT_DECISION_SQL,
    _INSERT_LEADERBOARD_SQL,
    _SCHEMA_DDL,
    _leaderboard_params,
    _row_from_leaderboard,
)

SCHEMA_TEXT = "\n".join(_SCHEMA_DDL)


class TestSchemaContract:
    def test_episode_id_is_text_not_uuid(self):
        """Regression: episode_id was typed UUID, but the app's episode ids
        are the composite '<session_id>:<board_index>' the API parses —
        the UUID cast rejected every decision INSERT."""
        assert "episode_id TEXT" in SCHEMA_TEXT
        assert "episode_id UUID" not in SCHEMA_TEXT
        assert "CAST(:episode_id AS UUID)" not in _INSERT_DECISION_SQL

    def test_leaderboard_table_is_created(self):
        """Regression: save/load_leaderboard hit a table that create_schema
        never created."""
        assert "CREATE TABLE IF NOT EXISTS leaderboard" in SCHEMA_TEXT
        assert "n_sessions INT" in SCHEMA_TEXT

    def test_contexts_table_records_its_rules(self):
        """A context's features and labels are rules-dependent (wrap,
        walls, board size) — the schema must persist the rules the context
        was built under, or the mismatch guard at session start is
        unenforceable."""
        assert "rules_config JSONB" in SCHEMA_TEXT

    def test_session_id_stays_uuid(self):
        """SessionRecord ids are uuid4 strings — those casts must stay."""
        assert "id UUID PRIMARY KEY" in SCHEMA_TEXT
        assert "CAST(:session_id AS UUID)" in _INSERT_DECISION_SQL


class TestLeaderboardRows:
    def test_params_default_n_sessions_and_keep_full_row(self):
        """Regression: the INSERT bound :n_sessions, a key the app never
        emits — every save failed on the missing bind param. It must default,
        and `detail` must keep the app's full row so load_leaderboard returns
        the same shape as the JSON store."""
        row = {
            "policy": "assisted",
            "mean_apples": 4.2,
            "mean_survival": 111.0,
            "outcomes": {"dead": 3, "won": 1},
            "n_boards": 4,
            "note": "best effort",
        }
        p = _leaderboard_params(row)
        assert p["policy"] == "assisted"
        assert p["n_sessions"] == 1
        assert json.loads(p["detail"]) == row
        # an explicit n_sessions is honored
        assert _leaderboard_params({**row, "n_sessions": 3})["n_sessions"] == 3

    def test_load_returns_the_full_row(self):
        stored = {  # what a SELECT row looks like (detail = JSONB string)
            "policy": "assisted", "mean_apples": 4.2, "mean_survival": 111.0,
            "n_sessions": 1,
            "detail": json.dumps({"policy": "assisted", "outcomes": {"dead": 3}}),
        }
        fake_row = SimpleNamespace(_mapping=stored)
        assert _row_from_leaderboard(fake_row) == {
            "policy": "assisted",
            "outcomes": {"dead": 3},
        }

    def test_insert_binds_only_declared_params(self):
        for key in ("policy", "mean_apples", "mean_survival", "n_sessions", "detail"):
            assert f":{key}" in _INSERT_LEADERBOARD_SQL


class TestSchemaAtStartup:
    async def test_lifespan_creates_schema_when_repo_supports_it(self, monkeypatch):
        """Regression: create_schema() existed but was never invoked at
        startup, so postgres deployments had no tables."""
        from backend import app as app_module

        calls: list[str] = []

        class Repo:
            async def create_schema(self):
                calls.append("created")

        monkeypatch.setattr(app_module, "storage", SimpleNamespace(repo=Repo()))
        async with app_module._lifespan(app_module.app):
            assert calls == ["created"]

    async def test_lifespan_skips_repos_without_create_schema(self, monkeypatch):
        from backend import app as app_module

        monkeypatch.setattr(app_module, "storage", SimpleNamespace(repo=object()))
        async with app_module._lifespan(app_module.app):
            pass  # must not raise (JSON store path)
