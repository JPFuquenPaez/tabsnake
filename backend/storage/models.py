"""Storage records (design §5 data model).

The design's PostgreSQL schema, expressed as typed Python records. The
default runtime is a durable JSON store (no Docker on the target machine);
the Postgres adapter activates via SNAKE_STORAGE=postgres + DATABASE_URL —
a config change, not a rewrite.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from backend.snake.encoder import SCHEMA_VERSION


def new_id() -> str:
    return str(uuid.uuid4())


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"


@dataclass
class ContextRecord:
    """CONTEXT table (design §5): one built context artifact."""

    id: str = field(default_factory=new_id)
    schema_version: str = SCHEMA_VERSION
    strategy: str = "teacher-v1"
    # The rules this context was built under: features AND teacher labels are
    # functions of the rules (wrap geometry, walls, board size, step limit).
    # Guards sessions against replaying a context against different rules.
    # Legacy contexts (built before this field) default to empty — unchecked.
    rules_config: dict[str, Any] = field(default_factory=dict)
    n_examples: int = 0
    n_features: int = 0
    class_balance: dict[str, int] = field(default_factory=dict)
    storage_uri: str = ""          # artifact URI (X/y arrays + holdout)
    built_at: str = field(default_factory=now_iso)
    warnings: list[str] = field(default_factory=list)
    aliases: list[dict] = field(default_factory=list)
    partitions: dict[str, int] = field(default_factory=dict)
    holdout_size: int = 0
    calibration_size: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)  # holdout eval report
    tabicl_version: str = ""
    checkpoint: str = ""
    device: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> ContextRecord:
        return cls(**d)


@dataclass
class SessionRecord:
    """SESSION table (design §5): one live/finished session."""

    id: str = field(default_factory=new_id)
    context_id: str = ""
    policy: str = "assisted"
    n_boards: int = 36
    ticks_per_second: float = 8.0
    rules_config: dict = field(default_factory=dict)
    seeds: dict = field(default_factory=dict)
    checkpoint_version: str = ""
    schema_version: str = SCHEMA_VERSION
    applied_actions: list[dict[int, str | None]] = field(default_factory=list)
    started_at: str = field(default_factory=now_iso)
    status: str = "running"        # running | paused | finished | failed
    abstention_threshold: float = 0.35
    n_estimators: int = 8
    temperature: float = 0.9
    label: str = ""                 # human-friendly name (UI)

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> SessionRecord:
        return cls(**d)


@dataclass
class EpisodeRecord:
    """EPISODE table (design §5): one board's outcome in a session."""

    id: str = field(default_factory=new_id)
    session_id: str = ""
    board_index: int = 0
    apples: int = 0
    survival_ticks: int = 0
    outcome: str = ""               # dead | won | step_limit
    reason: str = ""
    finished_at: str = field(default_factory=now_iso)

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> EpisodeRecord:
        return cls(**d)


@dataclass
class TickDecisionRecord:
    """TICK_DECISION table (design §5): one board's decision at one tick.

    Probability semantics: these estimate the TEACHER'S action label — NOT
    survival or apple-eating probability (design §1.2).
    """

    id: str = field(default_factory=new_id)
    episode_id: str = ""            # session+board composite; see storage layer
    session_id: str = ""
    tick: int = 0
    board_id: int = 0
    snapshot_id: dict = field(default_factory=dict)
    raw_probabilities: dict[str, float] = field(default_factory=dict)
    masked_probabilities: dict[str, float] = field(default_factory=dict)
    raw_move: str = ""
    applied_move: str = ""
    mask_intervened: bool = False
    fallback_used: bool = False
    zero_mass: bool = False
    tick_latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> TickDecisionRecord:
        return cls(**d)
