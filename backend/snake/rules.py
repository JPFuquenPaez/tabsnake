"""Game Rules Contract (design §2).

Every component — labels, danger features, masks, evaluation — derives from this
single contract. The expert policy and the safety mask compute hypothetical
transitions with the same function the engine uses, so they can never disagree
with the simulator.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

# Typed moves — the app's class mapping (design §1.2).
MOVES = ("up", "down", "left", "right")
MOVE_INDEX = {m: i for i, m in enumerate(MOVES)}

# Unit direction vectors, keyed by move name.
MOVE_DIRS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}

# Canonical fixed order for deterministic tie-breaks (mask fallback, teacher).
CANONICAL_MOVE_ORDER = ("up", "down", "left", "right")

# Opposite moves — direction reversal is ILLEGAL (design §2): the engine
# ignores a move that reverses the current direction; the mask treats it as
# unavailable, matching the engine.
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}

# Terminal outcomes.
OUTCOME_DEAD = "dead"          # collision with wall / obstacle / own body
OUTCOME_WON = "won"            # board filled
OUTCOME_STEP_LIMIT = "step_limit"  # configurable episode step limit
OUTCOME_ALIVE = "alive"


@dataclass(frozen=True)
class RulesConfig:
    """Immutable per-session rules contract (design §2 table)."""

    width: int = 20
    height: int = 20
    wrap: bool = False                 # solid walls by default; wrapped boundaries optional
    obstacles: tuple[tuple[int, int], ...] = ()  # fixed obstacle cells, per session config
    start_length: int = 3
    start_head: tuple[int, int] = (2, 10)  # fixed starting head; body extends leftwards
    start_dir: str = "right"           # starting direction, deterministic given seed
    step_limit: int = 500              # STEP_LIMIT termination (configurable)
    food_target: int | None = None     # apples to WIN if board-fill not reached first

    def __post_init__(self) -> None:
        if self.width < 5 or self.height < 5:
            raise ValueError("grid must be at least 5x5")
        if self.start_length < 2:
            raise ValueError("start_length must be >= 2")
        hx, hy = self.start_head
        if not (0 <= hx < self.width and 0 <= hy < self.height):
            raise ValueError("start_head outside the grid")
        if self.start_dir not in MOVES:
            raise ValueError(f"start_dir must be one of {MOVES}")
        for (ox, oy) in self.obstacles:
            if not (0 <= ox < self.width and 0 <= oy < self.height):
                raise ValueError("obstacle outside the grid")

    @property
    def n_cells(self) -> int:
        return self.width * self.height

    def cell_at(self, x: int, y: int) -> tuple[int, int] | None:
        """The board cell for raw coordinates: as-is when inside the grid;
        wrapped around the torus on wrap boards; None when outside a
        solid-wall board. One geometry definition shared by the engine's
        neighbors (teacher BFS, flood-fill, encoder occupancy)."""
        if 0 <= x < self.width and 0 <= y < self.height:
            return (x, y)
        if self.wrap:
            return (x % self.width, y % self.height)
        return None

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "wrap": self.wrap,
            "obstacles": [list(c) for c in self.obstacles],
            "start_length": self.start_length,
            "start_head": [int(self.start_head[0]), int(self.start_head[1])],
            "start_dir": self.start_dir,
            "step_limit": self.step_limit,
            "food_target": self.food_target,
        }

    @classmethod
    def from_dict(cls, d: dict) -> RulesConfig:
        return cls(
            width=d["width"], height=d["height"], wrap=d.get("wrap", False),
            obstacles=tuple(tuple(c) for c in d.get("obstacles", [])),
            start_length=d.get("start_length", 3),
            start_head=tuple(d.get("start_head", (2, 10))),  # type: ignore[arg-type]
            start_dir=d.get("start_dir", "right"),
            step_limit=d.get("step_limit", 500),
            food_target=d.get("food_target"),
        )


def initial_snake(rules: RulesConfig) -> list[tuple[int, int]]:
    """Deterministic initial snake: head at start_head, body trailing opposite the direction."""
    hx, hy = rules.start_head
    dx, dy = MOVE_DIRS[OPPOSITE[rules.start_dir]]
    snake = [(hx, hy)]
    for k in range(1, rules.start_length):
        # body cells behind the head along the direction axis
        cx, cy = hx + k * dx, hy + k * dy
        if not (0 <= cx < rules.width and 0 <= cy < rules.height):
            # fall back to in-grid extension (small boards)
            cx, cy = max(0, min(rules.width - 1, cx)), max(0, min(rules.height - 1, cy))
        snake.append((cx, cy))
    return snake


def derive_board_seed(session_seed: int, board_index: int) -> int:
    """Per-board seeds derived from the session seed — fully reproducible (design §2)."""
    return (session_seed * 1_000_003 + board_index * 7_919 + 42) % (2**31 - 1)


def board_rng(seed: int) -> random.Random:
    return random.Random(seed)
