"""Vectorized headless Game Engine (design §4.1).

Deterministic, seeded simulator implementing the rules contract. The
authoritative simulation runs server-side; the frontend is a pure renderer.

The single sealed transition function `transition()` is the ONLY place that
defines how a snake moves. The teacher policy, the safety masks, and the
engine itself all call it, so they can never disagree with the simulator.

Performance note: boards are 20×20 grids — plain Python sets/deques are
deterministic and fast at this scale (36 boards × ~4 grid sweeps ≈ 60k cell
ops per tick); NumPy enters where the model needs matrices (encoder). The
"vectorized" property of design §4.1 refers to the batch path — all boards
step and encode together per tick — which this engine implements.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

from .rules import (
    CANONICAL_MOVE_ORDER,
    MOVES,
    MOVE_DIRS,
    OPPOSITE,
    OUTCOME_ALIVE,
    OUTCOME_DEAD,
    OUTCOME_STEP_LIMIT,
    OUTCOME_WON,
    RulesConfig,
    board_rng,
    derive_board_seed,
    initial_snake,
)


# ---------------------------------------------------------------------------
# The sealed transition function (design §2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TransitionResult:
    """Result of one hypothetical engine transition.

    Attributes:
        applied_move: the move actually applied (reversal is ignored — the
            engine keeps the current direction, design §2).
        new_direction: direction after the move.
        new_head: the head cell after the move (None when leaving the grid).
        ate: whether the head lands on the apple (snake grows this tick).
        fatal: whether the transition kills the snake.
        reason: '' when fine, else 'wall' | 'obstacle' | 'self' | 'grid'.
    """

    applied_move: str
    new_direction: str
    new_head: tuple[int, int] | None
    ate: bool
    fatal: bool
    reason: str


def transition(
    rules: RulesConfig,
    snake: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    direction: str,
    move: str,
    apple: tuple[int, int] | None,
) -> TransitionResult:
    """The ONE definition of a Snake step (design §2). Pure — never mutates.

    Semantics (rules contract):
    - Direction reversal is ILLEGAL: the engine IGNORES a move that reverses
      the current direction and continues forward (the mask treats reversal
      as unavailable, matching the engine).
    - A move into the cell the tail currently occupies is legal if and only
      if the tail vacates on that step — i.e. the snake does not grow this
      tick, which happens exactly when the head does NOT land on the apple.
    - Collision with wall / obstacle / own body → fatal.
    """
    if move not in MOVES:
        raise ValueError(f"invalid move {move!r}")

    # Reversal: ignored by the engine — continue in the current direction.
    applied = move
    if move == OPPOSITE[direction]:
        applied = direction

    dx, dy = MOVE_DIRS[applied]
    hx, hy = snake[0]
    nx, ny = hx + dx, hy + dy

    # Wall
    if not (0 <= nx < rules.width and 0 <= ny < rules.height):
        if rules.wrap:
            nx, ny = nx % rules.width, ny % rules.height
        else:
            return TransitionResult(applied, direction, None, False, True, "wall")

    # Obstacle
    if (nx, ny) in rules.obstacles:
        return TransitionResult(applied, direction, (nx, ny), False, True, "obstacle")

    ate = apple is not None and (nx, ny) == apple
    # Tail-vacates rule: the tail cell is legal iff the snake does not grow
    # this tick (growth == landing on the apple).
    body: frozenset[tuple[int, int]] = frozenset(snake)
    tail = snake[-1]
    hit_tail_ok = (nx, ny) == tail and not ate
    if (nx, ny) in body and not hit_tail_ok:
        return TransitionResult(applied, direction, (nx, ny), False, True, "self")

    return TransitionResult(applied, applied, (nx, ny), ate, False, "")


def legal_moves(direction: str) -> list[str]:
    """Moves the engine would NOT ignore — all four minus the reversal."""
    return [m for m in CANONICAL_MOVE_ORDER if m != OPPOSITE[direction]]


# ---------------------------------------------------------------------------
# Board state
# ---------------------------------------------------------------------------

@dataclass
class Board:
    """One board's authoritative state. Mutated only via Board.step()."""

    rules: RulesConfig
    index: int
    seed: int
    rng: random.Random = field(init=False)
    snake: list[tuple[int, int]] = field(init=False)  # head first, tail last
    occupied: set[tuple[int, int]] = field(init=False)
    direction: str = field(init=False)
    apple: tuple[int, int] | None = field(init=False)
    apples_eaten: int = 0
    steps_since_apple: int = 0
    tick: int = 0
    outcome: str = OUTCOME_ALIVE
    reason: str = ""
    last_event: dict = field(default_factory=dict)

    # Row-major cell list — deterministic ordering for food spawn.
    _cells: tuple[tuple[int, int], ...] = field(init=False, default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.rng = board_rng(self.seed)
        self.snake = initial_snake(self.rules)
        self.occupied = set(self.snake)
        self.direction = self.rules.start_dir
        self._cells = tuple(
            (x, y) for y in range(self.rules.height) for x in range(self.rules.width)
        )
        self.apple = None
        self._spawn_apple()

    # -- construction helpers ----------------------------------------------
    @property
    def alive(self) -> bool:
        return self.outcome == OUTCOME_ALIVE

    @property
    def head(self) -> tuple[int, int]:
        return self.snake[0]

    @property
    def tail(self) -> tuple[int, int]:
        return self.snake[-1]

    @property
    def length(self) -> int:
        return len(self.snake)

    def _free_cells(self) -> list[tuple[int, int]]:
        blocked = self.occupied | set(self.rules.obstacles)
        return [c for c in self._cells if c not in blocked]

    def _spawn_apple(self) -> None:
        free = self._free_cells()
        if not free:
            # Board filled with snake — handled as WON in step(); apple stays None.
            return
        # Deterministic given the board's seed and prior RNG consumption.
        self.apple = free[self.rng.randrange(len(free))]

    # -- stepping -----------------------------------------------------------
    def step(self, move: str | None) -> dict:
        """Advance one tick. move=None → no input → continue forward.

        Returns the per-tick event dict. Terminal boards are no-ops.
        """
        if not self.alive:
            return {"type": "noop", "board": self.index}
        self.tick += 1
        if move is None:
            move = self.direction
        res = transition(self.rules, self.snake, self.direction, move, self.apple)
        assert res.new_head is not None or res.fatal

        if res.fatal:
            self.outcome = OUTCOME_DEAD
            self.reason = res.reason
            ev = {"type": "die", "board": self.index, "reason": res.reason, "tick": self.tick}
            self.last_event = ev
            return ev

        # Move head forward.
        self.snake.insert(0, res.new_head)
        self.occupied.add(res.new_head)
        self.direction = res.new_direction

        if res.ate:
            self.apples_eaten += 1
            self.steps_since_apple = 0
            self.apple = None
            free = self._free_cells()
            won_fill = len(self.snake) + len(self.rules.obstacles) >= self.rules.n_cells
            if won_fill or (
                self.rules.food_target is not None and self.apples_eaten >= self.rules.food_target
            ):
                self.outcome = OUTCOME_WON
                self.reason = "board_filled" if won_fill else "food_target"
                ev = {"type": "won", "board": self.index, "score": self.apples_eaten, "tick": self.tick}
                self.last_event = ev
                return ev
            self._spawn_apple()
            ev = {"type": "eat", "board": self.index, "score": self.apples_eaten, "tick": self.tick}
            self.last_event = ev
            return ev

        # No growth: tail vacates.
        tail = self.snake.pop()
        # A length-1 snake: the popped tail IS the head — keep it occupied.
        if self.snake and tail != self.snake[0]:
            self.occupied.discard(tail)
        self.steps_since_apple += 1
        if self.tick >= self.rules.step_limit:
            self.outcome = OUTCOME_STEP_LIMIT
            self.reason = "step_limit"
            ev = {"type": "step_limit", "board": self.index, "tick": self.tick}
            self.last_event = ev
            return ev
        ev = {"type": "move", "board": self.index, "tick": self.tick}
        self.last_event = ev
        return ev

    # -- read-only views ----------------------------------------------------
    def frame(self) -> dict:
        """Renderable frame — the frontend is a pure renderer (design §4.1)."""
        return {
            "id": self.index,
            "snake": [[int(x), int(y)] for x, y in self.snake],
            "apple": [int(self.apple[0]), int(self.apple[1])] if self.apple else None,
            "alive": self.alive,
            "outcome": self.outcome,
            "score": self.apples_eaten,
            "tick": self.tick,
            "dir": self.direction,
            "length": self.length,
        }

    def copy_state(self) -> Board:
        """Snapshot copy for hypothetical rollouts (teacher/masks/evaluation)."""
        b = Board.__new__(Board)
        b.rules = self.rules
        b.index = self.index
        b.seed = self.seed
        b.rng = self.rng  # NOT copied — RNG state shared; rollouts must not consume it
        b.snake = list(self.snake)
        b.occupied = set(self.occupied)
        b.direction = self.direction
        b.apple = self.apple
        b.apples_eaten = self.apples_eaten
        b.steps_since_apple = self.steps_since_apple
        b.tick = self.tick
        b.outcome = self.outcome
        b.reason = self.reason
        b.last_event = dict(self.last_event)
        b._cells = self._cells
        return b


# ---------------------------------------------------------------------------
# Multi-board engine with snapshot matching
# ---------------------------------------------------------------------------

class SnapshotMismatch(RuntimeError):
    """A step() was requested against a stale snapshot — discard, never apply."""


@dataclass(frozen=True)
class Snapshot:
    """State identity captured BEFORE inference (design §4.5/§4.7).

    Predictions are applied only to the matching state snapshot. Any pause,
    restart, context change, or board termination bumps an identity
    component, so stale results fail validation and are discarded.
    """

    generation: int   # bumped by restart / context change
    pause_epoch: int   # bumped by every pause/resume
    tick: int          # engine tick at capture
    board_ids: tuple[int, ...]  # ordered live board ids at capture

    @property
    def identity(self) -> dict:
        return {
            "generation": self.generation,
            "pause_epoch": self.pause_epoch,
            "tick": self.tick,
            "board_ids": list(self.board_ids),
        }


class GameEngine:
    """Deterministic, seeded, multi-board simulator (design §4.1).

    API: step(moves, snapshot), live_states(), alive_mask, finished_episodes().
    Dead/finished boards are excluded from the tick's inference batch.
    """

    def __init__(self, rules: RulesConfig, session_seed: int, n_boards: int):
        if not (1 <= n_boards <= 36):
            raise ValueError("n_boards must be 1..36 (SAP experiment scale)")
        self.rules = rules
        self.session_seed = session_seed
        self.n_boards = n_boards
        self.boards = [
            Board(rules, i, derive_board_seed(session_seed, i)) for i in range(n_boards)
        ]
        self.tick_count = 0
        self.generation = 0
        self.pause_epoch = 0

    # -- state identity -----------------------------------------------------
    def bump_generation(self) -> None:
        """Invalidate all in-flight snapshots (restart / context change)."""
        self.generation += 1

    def bump_pause_epoch(self) -> None:
        """Invalidate in-flight snapshots on pause/resume (design §4.5)."""
        self.pause_epoch += 1

    def capture_snapshot(self) -> Snapshot:
        return Snapshot(
            generation=self.generation,
            pause_epoch=self.pause_epoch,
            tick=self.tick_count,
            board_ids=tuple(b.index for b in self.boards if b.alive),
        )

    def _validate(self, snapshot: Snapshot) -> None:
        current = self.capture_snapshot()
        if (
            snapshot.generation != current.generation
            or snapshot.pause_epoch != current.pause_epoch
            or snapshot.tick != current.tick
            or snapshot.board_ids != current.board_ids
        ):
            raise SnapshotMismatch(
                f"stale snapshot {snapshot.identity} vs current {current.identity}"
            )

    # -- tick ---------------------------------------------------------------
    def step(
        self, moves: dict[int, str | None] | None, snapshot: Snapshot | None = None
    ) -> tuple[list[dict], list[dict]]:
        """Advance ALL live boards one tick.

        moves maps board_id → move (missing/None → continue forward).
        snapshot: if given, must match the current state identity, else
        SnapshotMismatch (the caller discards stale predictions, design §4.5).
        Returns (frames, events) — frames cover every board for rendering.
        """
        if snapshot is not None:
            self._validate(snapshot)
        events: list[dict] = []
        moves = moves or {}
        for b in self.boards:
            if not b.alive:
                continue
            ev = b.step(moves.get(b.index))
            events.append(ev)
        self.tick_count += 1
        return self.frames(), events

    def frames(self) -> list[dict]:
        return [b.frame() for b in self.boards]

    def alive_mask(self) -> list[bool]:
        return [b.alive for b in self.boards]

    def any_active(self) -> bool:
        return any(b.alive for b in self.boards)

    def live_states(self) -> list[Board]:
        """Live boards only — the inference batch (batch masking, design §4.1)."""
        return [b for b in self.boards if b.alive]

    def finished_episodes(self) -> list[dict]:
        """Episode records for finished boards (design §5 EPISODE)."""
        return [
            {
                "board_index": b.index,
                "apples": b.apples_eaten,
                "survival_ticks": b.tick,
                "outcome": b.outcome,
                "reason": b.reason,
            }
            for b in self.boards
            if not b.alive
        ]


# ---------------------------------------------------------------------------
# Replay (design §5): recorded applied moves re-run through the engine
# ---------------------------------------------------------------------------

def run_replay(
    rules: RulesConfig,
    session_seed: int,
    n_boards: int,
    applied_actions: list[dict[int, str | None]],
) -> GameEngine:
    """Bit-exact replay of the GAME (not of GPU inference, design §5).

    applied_actions: per session tick, a mapping board_id → applied move.
    Re-running the deterministic engine over the same seeds and moves
    reproduces the episode exactly, including apple placement.
    """
    eng = GameEngine(rules, session_seed, n_boards)
    for tick_moves in applied_actions:
        if not eng.any_active():
            break
        eng.step(tick_moves)
    return eng
