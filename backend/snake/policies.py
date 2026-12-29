"""Policy Layer (design §4.6): pure / assisted / assisted+abstention.

Three explicit policies, compared in Showdown mode:

| Policy | Behavior |
|--------|----------|
| pure model | Play the argmax move, even if fatal — honest raw imitation skill |
| assisted model (default) | Zero out probabilities of illegal (reversal) and — as explicit collision-avoidance assistance — legal-but-fatal moves; renormalize; argmax |
| assisted + abstention | Additionally fall back to the teacher when the max renormalized probability is below a threshold |

If all legal moves are fatal, play argmax (death is unavoidable). Zero-mass
branch: masking can zero out every action the model favors while safe actions
still exist (their predicted probabilities may all be zero). The mask never
divides by zero — it uses a documented deterministic fallback (first safe
action in canonical order), records the intervention as a mask-driven
decision, and flags the state as out-of-distribution for review.

The policy layer is deterministic game logic applied AFTER the model: the
model's probabilities inform, the mask decides what is safe.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .engine import Board, legal_moves, transition
from .rules import CANONICAL_MOVE_ORDER, MOVES, RulesConfig
from .teacher import teacher_move

# Policies
POLICY_PURE = "pure"
POLICY_ASSISTED = "assisted"
POLICY_ASSISTED_ABSTENTION = "assisted_abstention"
ALL_POLICIES = (POLICY_PURE, POLICY_ASSISTED, POLICY_ASSISTED_ABSTENTION)

# Baselines shown alongside (design §4.8: majority/random always shown)
BASELINE_RANDOM = "random"
BASELINE_TEACHER = "teacher"
BASELINE_MAJORITY = "majority"

# Default abstention threshold — must be calibrated on the masked pipeline
# (design §4.6). A threshold validated on raw outputs is invalid for masked
# outputs unless re-evaluated as such.
DEFAULT_ABSTENTION_THRESHOLD = 0.35


@dataclass
class PolicyDecision:
    """One board's final decision + audit trail (design §4.8: report mask
    interventions and fallback frequency separately)."""

    board_id: int
    applied_move: str
    raw_move: str
    raw_probabilities: dict[str, float]     # model output, action-order keyed
    masked_probabilities: dict[str, float]  # after illegal/fatal zeroing + renorm
    policy: str
    mask_intervened: bool       # mask changed the applied move vs argmax
    mask_zero_mass: bool        # zero-mass branch taken (all favored moves masked)
    fallback_used: bool         # teacher fallback (timeout / abstention)
    fallback_reason: str
    abstained: bool
    out_of_distribution: bool   # zero-mass branch flags the state as OOD
    teacher_move: str | None = None


def _proba_dict(proba_row: np.ndarray, action_order: list[str]) -> dict[str, float]:
    return {m: float(p) for m, p in zip(action_order, proba_row)}


def safe_moves_for(rules: RulesConfig, board: Board) -> set[str]:
    """Engine-legal moves that are not fatal this tick (tail-vacates included)
    — computed with the engine's own transition function."""
    return {
        m for m in legal_moves(board.direction)
        if not transition(rules, board.snake, board.direction, m, board.apple).fatal
    }


def apply_policy(
    rules: RulesConfig,
    board: Board,
    probabilities: dict[str, float],
    policy: str,
    *,
    action_order: list[str] | None = None,
    abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD,
) -> PolicyDecision:
    """Apply one policy to one board's probabilities (design §4.6).

    probabilities: move → probability, the model's raw output keyed by move
    (use _proba_dict to map an action_order row). action_order retained for
    audit: masks must never confuse array positions with moves.
    """
    if policy not in ALL_POLICIES:
        raise ValueError(f"unknown policy {policy!r}")

    legal = set(legal_moves(board.direction))
    safe = safe_moves_for(rules, board)
    raw_move = max(probabilities, key=probabilities.get)  # argmax by value

    if policy == POLICY_PURE:
        # Play the argmax move, even if fatal. If argmax is the reversal the
        # engine ignores it — still the model's raw choice (recorded as such).
        return PolicyDecision(
            board_id=board.index,
            applied_move=raw_move,
            raw_move=raw_move,
            raw_probabilities=dict(probabilities),
            masked_probabilities=dict(probabilities),
            policy=policy,
            mask_intervened=False,
            mask_zero_mass=False,
            fallback_used=False,
            fallback_reason="",
            abstained=False,
            out_of_distribution=False,
        )

    # --- Assisted (and assisted+abstention) ---------------------------------
    # Zero out illegal (reversal) and legal-but-fatal moves, renormalize.
    masked = {m: (p if (m in legal and m in safe) else 0.0)
              for m, p in probabilities.items()}
    mass = sum(masked.values())

    if mass <= 0.0:
        # All legal moves fatal → play argmax (death is unavoidable).
        if not safe:
            return PolicyDecision(
                board_id=board.index,
                applied_move=raw_move,
                raw_move=raw_move,
                raw_probabilities=dict(probabilities),
                masked_probabilities={m: 0.0 for m in probabilities},
                policy=policy,
                mask_intervened=False,
                mask_zero_mass=False,
                fallback_used=False,
                fallback_reason="all moves fatal — unavoidable",
                abstained=False,
                out_of_distribution=False,
            )
        # ZERO-MASS branch: safe actions exist but the model gave them all
        # zero mass. Deterministic documented fallback: first safe action in
        # the fixed canonical order. Flag the state as OOD for review.
        applied = next(m for m in CANONICAL_MOVE_ORDER if m in safe)
        return PolicyDecision(
            board_id=board.index,
            applied_move=applied,
            raw_move=raw_move,
            raw_probabilities=dict(probabilities),
            masked_probabilities=masked,
            policy=policy,
            mask_intervened=True,
            mask_zero_mass=True,
            fallback_used=False,
            fallback_reason="zero-mass branch — canonical safe fallback",
            abstained=False,
            out_of_distribution=True,
        )

    renorm = {m: p / mass for m, p in masked.items()}
    masked_argmax = max(renorm, key=renorm.get)

    if policy == POLICY_ASSISTED:
        return PolicyDecision(
            board_id=board.index,
            applied_move=masked_argmax,
            raw_move=raw_move,
            raw_probabilities=dict(probabilities),
            masked_probabilities=renorm,
            policy=policy,
            mask_intervened=masked_argmax != raw_move,
            mask_zero_mass=False,
            fallback_used=False,
            fallback_reason="",
            abstained=False,
            out_of_distribution=False,
        )

    # --- Assisted + abstention ------------------------------------------------
    max_renorm = renorm[masked_argmax]
    if max_renorm < abstention_threshold and safe:
        # Fall back to the teacher below the threshold — but NEVER onto an
        # illegal move: the teacher is engine-consistent by construction.
        t_move = teacher_move(rules, board)
        return PolicyDecision(
            board_id=board.index,
            applied_move=t_move,
            raw_move=raw_move,
            raw_probabilities=dict(probabilities),
            masked_probabilities=renorm,
            policy=policy,
            mask_intervened=masked_argmax != raw_move,
            mask_zero_mass=False,
            fallback_used=True,
            fallback_reason=f"max renormalized probability {max_renorm:.3f} < threshold {abstention_threshold:.3f}",
            abstained=True,
            out_of_distribution=False,
            teacher_move=t_move,
        )

    return PolicyDecision(
        board_id=board.index,
        applied_move=masked_argmax,
        raw_move=raw_move,
        raw_probabilities=dict(probabilities),
        masked_probabilities=renorm,
        policy=policy,
        mask_intervened=masked_argmax != raw_move,
        mask_zero_mass=False,
        fallback_used=False,
        fallback_reason="",
        abstained=False,
        out_of_distribution=False,
    )


def apply_policy_batch(
    rules: RulesConfig,
    boards: Iterable[Board],
    probabilities: np.ndarray,
    action_order: list[str],
    policy: str,
    *,
    abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD,
) -> list[PolicyDecision]:
    """Apply the policy to a whole tick batch (boards ordered like rows)."""
    boards = list(boards)
    assert len(boards) == len(probabilities), "rows must match boards"
    out: list[PolicyDecision] = []
    for i, b in enumerate(boards):
        row = probabilities[i]
        pmap: dict[str, float] = {}
        for j, m in enumerate(action_order):
            pmap[m] = float(row[j]) if j < len(row) else 0.0
        # ensure all four moves exist (action order may be a subset)
        for m in MOVES:
            pmap.setdefault(m, 0.0)
        out.append(
            apply_policy(
                rules, b, pmap, policy,
                action_order=action_order,
                abstention_threshold=abstention_threshold,
            )
        )
    return out


def majority_baseline(boards: Iterable[Board], dominant_move: str = "up") -> dict[int, str]:
    """Majority-class baseline: always the same move (design §4.8 shows it
    always, so model skill is never confused with class priors)."""
    return {b.index: dominant_move for b in boards}


def random_baseline(boards: Iterable[Board], rng) -> dict[int, str]:
    """Random baseline among engine-legal moves (an ordinary game interface
    would never feed a reversal)."""
    return {b.index: rng.choice(legal_moves(b.direction)) for b in boards}
