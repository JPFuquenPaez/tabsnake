"""Expert Teacher Policy (design §4.3) — the label source.

BFS to the apple with a survival check (flood-fill). Its moves are the
imitation labels. All hypothetical transitions use the ENGINE's transition
function, so the teacher can never disagree with the simulator.

Policy (design §4.3 pseudocode, implemented):
1. Engine-legal actions FIRST (reversal is ignored by the engine — a
   hypothetical transition through a reversal can look safe while the
   labeled action is actually unavailable).
2. Then collision safety among legal moves.
3. If no safe move: unavoidable death this tick — label a legal action.
4. Among safe moves, keep the spacious ones (flood-fill >= 90% of the best).
5. Take the BFS-to-apple first move if it is spacious; else the first
   spacious move (canonical deterministic order).

Determinism: every tie-break walks the fixed canonical move order, so the
same board always gets the same label.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from .engine import Board, TransitionResult, legal_moves, transition
from .rules import CANONICAL_MOVE_ORDER, MOVE_DIRS, MOVES, RulesConfig

# A move is "spacious" when its reachable space is >= 90% of the best move's.
SPACIOUS_THRESHOLD = 0.9


def _apply_hypothetical(rules: RulesConfig, board: Board, move: str) -> TransitionResult:
    """The teacher's ONLY way to look one step ahead — the engine's own
    transition function (design §2: labels, danger features, masks, evaluation
    all derive from this single contract)."""
    return transition(rules, board.snake, board.direction, move, board.apple)


def safe_moves(rules: RulesConfig, board: Board) -> list[str]:
    """Engine-legal moves that are not fatal this tick (tail-vacates included)."""
    out = []
    for m in legal_moves(board.direction):
        if not _apply_hypothetical(rules, board, m).fatal:
            out.append(m)
    return out


def _occupancy_after(board: Board, res: TransitionResult) -> set[tuple[int, int]]:
    """Cells occupied by the snake immediately after the hypothetical move.

    Mirrors Board.step(): head added; tail vacates when the snake does not
    grow (it grows exactly when the move eats the apple).
    """
    if res.fatal or res.new_head is None:
        return set(board.occupied)
    occ = set(board.occupied)
    occ.add(res.new_head)
    if not res.ate:
        occ.discard(board.snake[-1])
    return occ


def flood_fill_space(rules: RulesConfig, board: Board, move: str) -> int:
    """Reachable free space after the hypothetical move (design §4.2 mobility).

    BFS over free cells on the post-move board — how much of the board the
    snake can still reach. 0 when the move is fatal (or leaves the grid).
    Obstacles and walls both block. The apple cell is walkable.
    """
    res = _apply_hypothetical(rules, board, move)
    if res.fatal or res.new_head is None:
        return 0
    occ = _occupancy_after(board, res)
    blocked = occ | set(rules.obstacles)

    seen = {res.new_head}
    frontier = deque([res.new_head])
    space = 0
    while frontier:
        cx, cy = frontier.popleft()
        for dx, dy in MOVE_DIRS.values():
            cell = rules.cell_at(cx + dx, cy + dy)
            if cell is None or cell in blocked or cell in seen:
                continue
            seen.add(cell)
            space += 1
            frontier.append(cell)
    return space


def _cell_free_at(
    cell: tuple[int, int],
    t: int,
    body_index: dict[tuple[int, int], int],
    body_len: int,
    occupied_now: set[tuple[int, int]],
    obstacles: tuple[tuple[int, int], ...],
) -> bool:
    """Time-aware cell availability for BFS (design §4.2 path signal).

    A body segment at index i (0 = head) vacates its cell once the snake has
    advanced (body_len - i) steps without eating — the tail vacates rule
    projected forward. Eating only delays vacating (conservative: the path
    may be judged blocked when it is actually free, never the reverse).
    t = number of steps from the search start.
    """
    if cell in obstacles:
        return False
    idx = body_index.get(cell)
    if idx is None:
        return True
    return t >= body_len - idx


def bfs_path(rules: RulesConfig, board: Board) -> tuple[str | None, int]:
    """Shortest engine-consistent path to the apple: (first move, length).

    BFS with one-step lookahead semantics: the successor cells of the head
    are computed with the engine transition function (reversal excluded,
    tail-vacates honored for the first step); deeper search uses the
    time-aware vacancy approximation above. Returns (None, 0) when no path
    exists (or there is no apple). ONE search yields both the teacher's
    first move and the encoder's path-length feature, so the two can never
    disagree (the encoder previously ran a second, legality-blind BFS whose
    shortest path could start with an engine-ignored reversal).
    """
    if board.apple is None:
        return None, 0
    target = board.apple
    head = board.head
    body_len = board.length
    body_index = {cell: i for i, cell in enumerate(board.snake)}
    occupied_now = set(board.occupied)
    obstacles = rules.obstacles

    # queue entries: (cell, t, first_move)
    start_t = 0
    visited = {(head, 0)}
    queue: deque[tuple[tuple[int, int], int, str | None]] = deque([(head, start_t, None)])
    while queue:
        (cx, cy), t, first = queue.popleft()
        if (cx, cy) == target:
            return first, t
        candidates: list[str]
        if first is None:
            # First expansion: engine-legal moves only (reversal is ignored
            # by the engine — the labeled action must be available).
            candidates = legal_moves(board.direction)
        else:
            candidates = list(MOVES)
        for m in candidates:
            dx, dy = MOVE_DIRS[m]
            cell = rules.cell_at(cx + dx, cy + dy)
            if cell is None:
                continue
            nt = t + 1
            if not _cell_free_at(cell, nt, body_index, body_len, occupied_now, obstacles):
                continue
            key = (cell, min(nt, body_len))  # after the body has fully vacated, time stops mattering
            if key in visited:
                continue
            visited.add(key)
            queue.append((cell, nt, first if first is not None else m))
    return None, 0


def bfs_first_move(rules: RulesConfig, board: Board) -> str | None:
    """First move of a shortest engine-consistent path to the apple."""
    return bfs_path(rules, board)[0]


def teacher_move(rules: RulesConfig, board: Board) -> str:
    """The expert policy — the imitation label (design §4.3)."""
    legal = legal_moves(board.direction)  # 1. engine-legal FIRST
    safe = [m for m in legal if not _apply_hypothetical(rules, board, m).fatal]  # 2.
    if not safe:
        # 3. Unavoidable death this tick — label a legal action.
        return legal[0]

    spaces = {m: flood_fill_space(rules, board, m) for m in safe}
    max_space = max(spaces.values())
    spacious = [m for m in safe if spaces[m] >= SPACIOUS_THRESHOLD * max_space]  # 4.

    path = bfs_first_move(rules, board)  # 5.
    if path is not None and path in spacious:
        return path
    # deterministic: canonical order among spacious moves
    for m in CANONICAL_MOVE_ORDER:
        if m in spacious:
            return m
    return spacious[0]


def teacher_rollout(
    rules: RulesConfig,
    seed: int,
    max_ticks: int | None = None,
    board_index: int = 0,
) -> tuple[list[dict], dict]:
    """Play one full teacher episode. Returns (per-tick examples, episode summary).

    Each example: {"features": ..., "state": ..., "move": ...} — features are
    filled in later by the encoder (kept separate: this module is pure game
    logic + teacher labels). Episode summary matches design §5 EPISODE.
    """
    board = Board(rules, board_index, seed)
    limit = max_ticks if max_ticks is not None else rules.step_limit
    examples: list[dict] = []
    while board.alive and board.tick < limit:
        move = teacher_move(rules, board)
        examples.append(
            {
                # deep-ish snapshot of the state at decision time
                "snake": list(board.snake),
                "direction": board.direction,
                "apple": board.apple,
                "apples_eaten": board.apples_eaten,
                "steps_since_apple": board.steps_since_apple,
                "tick": board.tick,
                "move": move,
            }
        )
        board.step(move)
    summary = {
        "board_index": board.index,
        "apples": board.apples_eaten,
        "survival_ticks": board.tick,
        "outcome": board.outcome,
        "reason": board.reason,
    }
    return examples, summary


def moves_for_boards(rules: RulesConfig, boards: Iterable[Board]) -> dict[int, str]:
    """Teacher decisions for a batch of boards (fallback + baseline path)."""
    return {b.index: teacher_move(rules, b) for b in boards}
