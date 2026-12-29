"""State Encoder (design §4.2): board → ONE lossy tabular row, schema v1.

The encoder produces a LOSSY summary of the board, not a complete
representation: different body arrangements can produce identical feature
rows while requiring different moves. This limitation is documented and
evaluated (design §4.8 A/B); identical rows with different teacher labels
are representation aliases, kept and flagged — never silently deduped.

Design rules honored:
- Features come from the board alone (no future leakage — the encoder cannot
  see upcoming food or RNG state).
- Relative encodings (apple delta, normalized by grid size) generalize
  across positions.
- Danger/mobility computed with the ENGINE's transition function.
- The schema is VERSIONED: a context built for schema v1 is rejected
  against schema v2, never imputed.
"""
from __future__ import annotations

from collections import deque
from typing import Iterable

import numpy as np

from .engine import Board, legal_moves, transition
from .rules import CANONICAL_MOVE_ORDER, MOVES, MOVE_DIRS, RulesConfig
from .teacher import bfs_first_move, flood_fill_space

# --- Schema v1 ---------------------------------------------------------------
# Ordered feature names. The context artifact stores SCHEMA_VERSION; any
# mismatch at session start is a hard rejection (design §4.2).
FEATURES_V1: tuple[str, ...] = (
    # Head & direction (normalized)
    "head_x", "head_y", "dir_x", "dir_y",
    # Apple (relative, size-independent)
    "apple_dx", "apple_dy", "apple_ahead", "apple_left", "apple_right",
    # Immediate danger — engine transition function (incl. tail-vacates)
    "danger_ahead", "danger_left", "danger_right",
    # Wall distances (4)
    "wall_up", "wall_down", "wall_left", "wall_right",
    # Body awareness
    "body_length", "tail_x", "tail_y",
    # Local occupancy — 8-neighborhood of the head (1 = occupied/wall)
    "occ_n", "occ_ne", "occ_e", "occ_se", "occ_s", "occ_sw", "occ_w", "occ_nw",
    # Local occupancy — 3×3 window occupancy count (0..8)
    "occ_count_3x3",
    # Mobility — reachable free space per hypothetical move
    "flood_ahead", "flood_left", "flood_right",
    # Path signal
    "path_to_apple_exists", "path_len",
    # Session dynamics
    "steps_since_apple", "apples_eaten",
)

SCHEMA_VERSION = "v1"
N_FEATURES = len(FEATURES_V1)  # 35 — within TabICL's reported 2–100 range


# Canonical move triples used by relative features. "ahead/left/right" are
# defined relative to the CURRENT direction, using the engine-legal frame.
_REL_FRAME: dict[str, tuple[str, str, str]] = {
    # current_dir: (ahead, left, right)
    "up":    ("up", "left", "right"),
    "down":  ("down", "right", "left"),
    "left":  ("left", "down", "up"),
    "right": ("right", "up", "down"),
}

_NEIGHBORS: tuple[tuple[str, tuple[int, int]], ...] = (
    ("n", (0, -1)), ("ne", (1, -1)), ("e", (1, 0)), ("se", (1, 1)),
    ("s", (0, 1)), ("sw", (-1, 1)), ("w", (-1, 0)), ("nw", (-1, -1)),
)


def _rel_moves(direction: str) -> tuple[str, str, str]:
    return _REL_FRAME[direction]


def _bfs_path_len(rules: RulesConfig, board: Board) -> int:
    """Path length (head → apple) matching the teacher's BFS semantics."""
    if board.apple is None:
        return rules.n_cells
    target = board.apple
    head = board.head
    body_len = board.length
    body_index = {cell: i for i, cell in enumerate(board.snake)}
    obstacles = rules.obstacles

    visited = {(head, 0)}
    queue: deque[tuple[tuple[int, int], int]] = deque([(head, 0)])
    while queue:
        (cx, cy), t = queue.popleft()
        if (cx, cy) == target:
            return t
        for ddx, ddy in MOVE_DIRS.values():
            cell = rules.cell_at(cx + ddx, cy + ddy)
            if cell is None:
                continue
            nt = t + 1
            if cell in obstacles:
                continue
            # Time-aware vacancy: segment i vacates after (body_len - i) steps.
            idx = body_index.get(cell)
            if idx is not None and nt < body_len - idx:
                continue
            key = (cell, min(nt, body_len))
            if key in visited:
                continue
            visited.add(key)
            queue.append((cell, nt))
    return rules.n_cells  # no path


def encode_state(rules: RulesConfig, board: Board) -> dict[str, float]:
    """Encode one board state as one feature row (schema v1).

    Pure function of the visible board — no future leakage (the encoder
    cannot see upcoming food or RNG state).
    """
    w, h = rules.width, rules.height
    hx, hy = board.head
    ddx, ddy = MOVE_DIRS[board.direction]
    tail_x, tail_y = board.tail

    # Apple-relative signal (relative to head, normalized by grid size).
    if board.apple is not None:
        ax, ay = board.apple
        apple_dx = (ax - hx) / w
        apple_dy = (ay - hy) / h
        ahead_m, left_m, right_m = _rel_moves(board.direction)
        adx, ady = MOVE_DIRS[ahead_m]
        ldx, ldy = MOVE_DIRS[left_m]
        rdx, rdy = MOVE_DIRS[right_m]
        apple_ahead = float((ax - hx) * adx + (ay - hy) * ady > 0)
        apple_left = float((ax - hx) * ldx + (ay - hy) * ldy > 0)
        apple_right = float((ax - hx) * rdx + (ay - hy) * rdy > 0)
    else:
        apple_dx = apple_dy = 0.0
        apple_ahead = apple_left = apple_right = 0.0

    # Danger — the engine's own transition function (tail-vacates honored).
    ahead_m, left_m, right_m = _rel_moves(board.direction)
    danger_ahead = float(transition(rules, board.snake, board.direction, ahead_m, board.apple).fatal)
    danger_left = float(transition(rules, board.snake, board.direction, left_m, board.apple).fatal)
    danger_right = float(transition(rules, board.snake, board.direction, right_m, board.apple).fatal)

    # Wall distances from head (normalized; larger = farther from that wall,
    # ≈0 = adjacent). On wrap boards there are no walls: all four read as the
    # maximum distance (1.0).
    if rules.wrap:
        wall_up = wall_down = wall_left = wall_right = 1.0
    else:
        wall_up = (hy + 1) / h
        wall_down = (h - hy) / h
        wall_left = (hx + 1) / w
        wall_right = (w - hx) / w

    # Local occupancy — 8-neighborhood of the head (1 = body/obstacle/wall).
    # On wrap boards, off-grid neighbors wrap to the opposite edge instead
    # of counting as walls.
    occupied = board.occupied | set(rules.obstacles)
    occ_flags: dict[str, float] = {}
    for name, (ndx, ndy) in _NEIGHBORS:
        cell = rules.cell_at(hx + ndx, hy + ndy)
        if cell is None:
            occ_flags[name] = 1.0  # wall counts as occupied (solid walls only)
        elif cell in occupied:
            occ_flags[name] = 1.0
        else:
            occ_flags[name] = 0.0
    occ_count = sum(occ_flags.values())

    # Mobility — reachable free space per hypothetical move (flood-fill).
    flood_ahead = float(flood_fill_space(rules, board, ahead_m)) / rules.n_cells
    flood_left = float(flood_fill_space(rules, board, left_m)) / rules.n_cells
    flood_right = float(flood_fill_space(rules, board, right_m)) / rules.n_cells

    # Path signal — engine-consistent BFS (teacher's semantics).
    path_first = bfs_first_move(rules, board)
    path_exists = float(path_first is not None)
    path_len = _bfs_path_len(rules, board) if path_first is not None else float(rules.n_cells)

    return {
        "head_x": hx / w, "head_y": hy / h,
        "dir_x": float(ddx), "dir_y": float(ddy),
        "apple_dx": apple_dx, "apple_dy": apple_dy,
        "apple_ahead": apple_ahead, "apple_left": apple_left, "apple_right": apple_right,
        "danger_ahead": danger_ahead, "danger_left": danger_left, "danger_right": danger_right,
        "wall_up": wall_up, "wall_down": wall_down,
        "wall_left": wall_left, "wall_right": wall_right,
        "body_length": board.length / rules.n_cells,
        "tail_x": tail_x / w, "tail_y": tail_y / h,
        **{f"occ_{k}": v for k, v in occ_flags.items()},
        "occ_count_3x3": float(occ_count),
        "flood_ahead": flood_ahead, "flood_left": flood_left, "flood_right": flood_right,
        "path_to_apple_exists": path_exists,
        "path_len": path_len / rules.n_cells,
        "steps_since_apple": float(board.steps_since_apple),
        "apples_eaten": float(board.apples_eaten),
    }


def encode_states(rules: RulesConfig, boards: Iterable[Board]) -> tuple[np.ndarray, list[int]]:
    """Encode the live boards of a tick → (feature matrix [n, N_FEATURES], board_ids)."""
    ids: list[int] = []
    rows: list[dict[str, float]] = []
    for b in boards:
        ids.append(b.index)
        rows.append(encode_state(rules, b))
    X = np.zeros((len(rows), N_FEATURES), dtype=np.float64)
    for i, row in enumerate(rows):
        for j, feat in enumerate(FEATURES_V1):
            X[i, j] = row[feat]
    return X, ids
