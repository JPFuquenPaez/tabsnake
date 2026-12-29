"""Context Builder (design §4.3, §4.4): the labeled example set.

The context is the labeled example set — by the ICL contract, the examples
ARE the model. The builder allocates a TOTAL row budget ACROSS the four
classes, with per-class caps and explicit redistribution of shortages:

- total_budget allocated across the 4 move classes, each capped at
  max_class_share (default 40%) so no move dominates.
- If a class has fewer available examples than its share, the surplus is
  redistributed to the other classes (bounded by their caps and availability).
- The result always contains a valid mapping for ALL FOUR moves — a class
  with zero examples aborts the build (the model could never predict that
  move).

Quality rules (design §4.3):
- Class balance enforced with a total budget across the four available classes.
- Examples drawn from diverse episodes (seeds, board sizes, game phases).
- Deduplication happens WITHIN the context partition only, after episode-level
  partitions are frozen. Identical feature rows with different teacher labels
  are NOT arbitrarily deduplicated — they are flagged as representation
  aliases (the lossy schema maps distinct states to one row) and kept, because
  they expose the representation's limitation rather than noise to be cleaned.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .encoder import FEATURES_V1, N_FEATURES, SCHEMA_VERSION, encode_state
from .engine import Board
from .rules import MOVES, RulesConfig, derive_board_seed
from .teacher import teacher_move

# TabICL's tested guidance (design §4.4): 300–100K context rows, 2–100 features.
TABICL_MIN_ROWS = 300
TABICL_MAX_ROWS = 100_000
TABICL_MIN_FEATURES = 2
TABICL_MAX_FEATURES = 100

# Default context build parameters (design §4.4).
DEFAULT_TOTAL_BUDGET = 4000
DEFAULT_MAX_CLASS_SHARE = 0.4

# Episode-level partition fractions — frozen BEFORE any selection (design §4.8).
HOLDOUT_FRACTION = 0.2
CALIBRATION_FRACTION = 0.1

Partition = Literal["context", "holdout", "calibration"]


def episode_partition(episode_seed: int) -> str:
    """Episode-level partition assignment.

    Frozen by hash BEFORE any filtering/selection/calibration (design §4.8:
    freeze episode partitions first). All examples from one episode share its
    partition, so no state from a holdout episode ever leaks into the context.
    """
    h = hashlib.sha256(f"snake-episode:{episode_seed}".encode()).digest()
    roll = int.from_bytes(h[:4], "big") / 2**32
    if roll < HOLDOUT_FRACTION:
        return "holdout"
    if roll < HOLDOUT_FRACTION + CALIBRATION_FRACTION:
        return "calibration"
    return "context"


@dataclass
class Example:
    """One labeled (state, teacher move) pair."""

    features: np.ndarray            # [N_FEATURES] float64, schema v1
    move: str                       # teacher label ∈ MOVES
    partition: str                 # context | holdout | calibration
    episode_seed: int
    tick: int
    source: str = "teacher"
    feature_hash: str = field(init=False)

    def __post_init__(self) -> None:
        self.feature_hash = hashlib.sha1(
            np.asarray(self.features, dtype=np.float64).tobytes()
        ).hexdigest()


def generate_examples(
    rules: RulesConfig,
    *,
    n_episodes: int = 200,
    seed: int = 0,
    max_ticks_per_episode: int | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> list[Example]:
    """Generate labeled examples from diverse teacher episodes.

    Single deterministic pass per episode: play the teacher, encode each
    pre-decision state, label it with the teacher's move. Episodes vary by
    derived seed — diverse games (design §4.3).
    """
    examples: list[Example] = []
    limit = max_ticks_per_episode
    for i in range(n_episodes):
        ep_seed = derive_board_seed(seed, i)
        partition = episode_partition(ep_seed)
        board = Board(rules, 0, ep_seed)
        max_ticks = limit if limit is not None else rules.step_limit
        while board.alive and board.tick < max_ticks:
            move = teacher_move(rules, board)
            feats = encode_state(rules, board)
            examples.append(
                Example(
                    features=feats_row(feats),
                    move=move,
                    partition=partition,
                    episode_seed=ep_seed,
                    tick=board.tick,
                )
            )
            board.step(move)
        if progress_cb is not None:
            progress_cb(i + 1, n_episodes)
    return examples


def feats_row(feats: dict[str, float]) -> np.ndarray:
    """Feature dict → ordered row matching FEATURES_V1."""
    return np.asarray([feats[name] for name in FEATURES_V1], dtype=np.float64)


@dataclass
class ContextBuildResult:
    """The built context + hygiene report (design §4.8)."""

    X_context: np.ndarray           # [n, N_FEATURES]
    y_context: np.ndarray           # [n] int class indices
    class_names: list[str]          # ordered classes == MOVES order
    schema_version: str
    n_examples: int
    class_balance: dict[str, int]
    strategy: str
    warnings: list[str] = field(default_factory=list)
    aliases: list[dict] = field(default_factory=list)
    partitions: dict[str, int] = field(default_factory=dict)
    holdout: np.ndarray | None = None   # X of held-out examples
    holdout_y: np.ndarray | None = None
    holdout_moves: list[str] | None = None
    calibration: np.ndarray | None = None
    calibration_y: np.ndarray | None = None
    calibration_moves: list[str] | None = None
    seen_feature_hashes: set[str] = field(default_factory=set)

    @property
    def context_hash(self) -> str:
        return hashlib.sha1(
            f"{self.schema_version}:{self.strategy}:{self.n_examples}:"
            f"{self.class_balance}".encode()
        ).hexdigest()


class ContextBuilder:
    """Assembles the labeled (state, move) context for TabICL (design §4.4).

    Budget arithmetic (4 classes):
    - total_budget is allocated ACROSS the four classes, with each class
      capped at max_class_share (default 40%) so no move dominates.
    - If a class has fewer available examples than its share, the surplus
      is redistributed to the other classes (bounded by their caps and
      availability).
    - The result always contains a valid mapping for ALL FOUR moves (a class
      with zero examples aborts the build — the model could never predict
      that move).
    """

    def __init__(self, total_budget: int = DEFAULT_TOTAL_BUDGET,
                 max_class_share: float = DEFAULT_MAX_CLASS_SHARE):
        if total_budget < 4:
            raise ValueError("total_budget must cover at least one example per class")
        if not (0.25 <= max_class_share <= 1.0):
            raise ValueError("max_class_share must be within [0.25, 1.0]")
        self.total_budget = total_budget
        self.max_class_share = max_class_share

    # -- budget allocation ---------------------------------------------------
    def _allocate(self, available: dict[str, int]) -> dict[str, int]:
        """Budgeted allocation across the four classes (redistribution of
        shortages, per-class caps). available: move → usable example count."""
        classes = list(MOVES)
        n_classes = len(classes)
        per_class_cap = math.floor(self.total_budget * self.max_class_share)
        # equal shares first
        alloc = {c: min(self.total_budget // n_classes, available[c], per_class_cap)
                 for c in classes}
        # redistribute shortages
        for _round in range(n_classes):  # bounded rounds
            spent = sum(alloc.values())
            if spent >= self.total_budget:
                break
            shortage = self.total_budget - spent
            # classes that can still take rows
            receivers = [c for c in classes
                         if alloc[c] < min(available[c], per_class_cap)]
            if not receivers:
                break
            give = shortage // len(receivers)
            if give == 0:
                # give the remainder one-by-one in canonical order
                for c in receivers:
                    if spent >= self.total_budget:
                        break
                    if alloc[c] < min(available[c], per_class_cap):
                        alloc[c] += 1
                        spent += 1
                break
            for c in receivers:
                room = min(available[c], per_class_cap) - alloc[c]
                add = min(give, room, self.total_budget - spent)
                alloc[c] += add
                spent += add
        return alloc

    # -- build ----------------------------------------------------------------
    def build(self, examples: list[Example]) -> ContextBuildResult:
        """Assemble the context from ALL generated examples.

        Steps (order matters — design §4.8):
        1. Partitions are already frozen at episode level (generate_examples).
        2. Deduplicate WITHIN the context partition only; identical rows
           with different labels are kept as representation aliases.
        3. Audit cross-partition feature overlap (seen vs unseen report).
        """
        by_partition: dict[str, list[Example]] = {"context": [], "holdout": [], "calibration": []}
        for ex in examples:
            by_partition.setdefault(ex.partition, []).append(ex)

        ctx_pool = by_partition["context"]

        # Zero-class abort: the model could never predict that move.
        class_counts = Counter(ex.move for ex in ctx_pool)
        for m in MOVES:
            if class_counts.get(m, 0) == 0:
                raise ValueError(
                    f"class {m!r} has zero examples in the context partition — "
                    "generate more episodes (the model could never predict this move)"
                )

        # Dedup within the context partition ONLY (identical feature rows):
        # collapse same-label duplicates; keep different-label ones as aliases.
        seen: dict[str, str] = {}  # feature_hash → first move seen
        kept: set[tuple[str, str]] = set()  # (feature_hash, move) already kept
        deduped: list[Example] = []
        alias_rows: list[dict] = []
        for ex in ctx_pool:
            prior = seen.get(ex.feature_hash)
            pair = (ex.feature_hash, ex.move)
            if prior is None:
                seen[ex.feature_hash] = ex.move
                deduped.append(ex)
                kept.add(pair)
            elif pair not in kept:
                # representation alias — the lossy schema maps distinct states
                # to one row; keep it, flag it (design §4.3).
                deduped.append(ex)
                kept.add(pair)
                alias_rows.append(
                    {"feature_hash": ex.feature_hash, "moves": sorted({prior, ex.move})}
                )
            # else: exact duplicate (same row, same label) — collapsed.

        # Budget allocation across the four classes.
        avail = Counter(ex.move for ex in deduped)
        alloc = self._allocate({m: avail.get(m, 0) for m in MOVES})

        # Take examples per class, spread across the WHOLE game-phase range:
        # order by (tick, episode_seed) and take an even stride. A round-robin
        # starting at tick 0 of every episode starved late-game states
        # (long snake, crowded board) whenever the budget was smaller than
        # the pool (design §4.3 diversity).
        per_class: dict[str, list[Example]] = {m: [] for m in MOVES}
        by_class: dict[str, list[Example]] = {m: [] for m in MOVES}
        for ex in deduped:
            by_class[ex.move].append(ex)
        for m in MOVES:
            ordered = sorted(by_class[m], key=lambda ex: (ex.tick, ex.episode_seed))
            n = len(ordered)
            want = alloc[m]
            if n == 0 or want <= 0:
                continue
            if want >= n:
                per_class[m] = ordered
                continue
            if want == 1:
                per_class[m] = [ordered[n // 2]]
            else:
                # even stride over the tick-ordered list: early, mid and
                # late game all appear; integer indices are exact and
                # duplicate-free
                per_class[m] = [
                    ordered[(i * (n - 1)) // (want - 1)] for i in range(want)
                ]

        chosen = per_class[MOVES[0]] + per_class[MOVES[1]] + per_class[MOVES[2]] + per_class[MOVES[3]]

        # Deterministic shuffle for stable-but-mixed row order (seeded).
        rng = np.random.default_rng(1234)
        order = rng.permutation(len(chosen))
        chosen = [chosen[i] for i in order]

        X = np.vstack([ex.features for ex in chosen]) if chosen else np.zeros((0, N_FEATURES))
        y = np.asarray([MOVES.index(ex.move) for ex in chosen], dtype=np.int64)

        # Warnings (TabICL guidance ranges — design §4.4).
        warnings: list[str] = []
        if not (TABICL_MIN_ROWS <= len(chosen) <= TABICL_MAX_ROWS):
            warnings.append(
                f"context size {len(chosen)} outside TabICL's tested range "
                f"({TABICL_MIN_ROWS}–{TABICL_MAX_ROWS} rows)"
            )
        if not (TABICL_MIN_FEATURES <= N_FEATURES <= TABICL_MAX_FEATURES):
            warnings.append(
                f"feature count {N_FEATURES} outside TabICL's tested range "
                f"({TABICL_MIN_FEATURES}–{TABICL_MAX_FEATURES})"
            )

        # Cross-partition overlap audit (design §4.8: seen vs unseen honesty).
        ctx_hashes = {ex.feature_hash for ex in chosen}
        holdout = by_partition["holdout"]
        calibration = by_partition["calibration"]
        seen_feature_hashes = ctx_hashes

        def _xy(pool: list[Example]) -> tuple[np.ndarray, np.ndarray, list[str]]:
            Xp = np.vstack([ex.features for ex in pool]) if pool else np.zeros((0, N_FEATURES))
            yp = np.asarray([MOVES.index(ex.move) for ex in pool], dtype=np.int64)
            moves = [ex.move for ex in pool]
            return Xp, yp, moves

        Xh, yh, hmoves = _xy(holdout)
        Xc, yc, cmoves = _xy(calibration)

        # balance report
        balance = dict(Counter(ex.move for ex in chosen))
        partitions = {
            "context": len(chosen),
            "holdout": len(holdout),
            "calibration": len(calibration),
            "generated_total": len(examples),
        }

        return ContextBuildResult(
            X_context=X, y_context=y, class_names=list(MOVES),
            schema_version=SCHEMA_VERSION, n_examples=len(chosen),
            class_balance=balance, strategy="teacher-v1", warnings=warnings,
            aliases=alias_rows, partitions=partitions,
            holdout=Xh, holdout_y=yh, holdout_moves=hmoves,
            calibration=Xc, calibration_y=yc, calibration_moves=cmoves,
            seen_feature_hashes=seen_feature_hashes,
        )
