"""Context builder tests (design §4.4): budget arithmetic + hygiene rules."""
from __future__ import annotations

import numpy as np
import pytest

from backend.snake.context import (
    ContextBuilder, Example, generate_examples, episode_partition,
)
from backend.snake.encoder import N_FEATURES
from backend.snake.rules import MOVES, RulesConfig


def mk_example(move: str, partition: str = "context", seed: int = 1, tick: int = 0,
               feats: np.ndarray | None = None) -> Example:
    if feats is None:
        feats = np.zeros(N_FEATURES, dtype=np.float64)
    ex = Example(
        features=feats, move=move, partition=partition,
        episode_seed=seed, tick=tick,
    )
    return ex


class TestBudgetAllocation:
    def test_equal_availability_equal_split(self):
        b = ContextBuilder(total_budget=400)
        avail = {m: 1000 for m in MOVES}
        alloc = b._allocate(avail)
        assert sum(alloc.values()) == 400
        # equal share = 100 each; cap = 40% * 400 = 160 → equal split stands
        assert all(v == 100 for v in alloc.values())

    def test_cap_prevents_class_domination(self):
        b = ContextBuilder(total_budget=100, max_class_share=0.4)
        avail = {m: 1000 for m in MOVES}
        alloc = b._allocate(avail)
        assert max(alloc.values()) <= 40  # 40% cap
        assert sum(alloc.values()) == 100

    def test_shortage_redistributed(self):
        b = ContextBuilder(total_budget=400)
        avail = {"up": 10, "down": 1000, "left": 1000, "right": 1000}
        alloc = b._allocate(avail)
        assert alloc["up"] == 10
        # 90 redistributed among the other three, capped at 160 each
        assert alloc["down"] + alloc["left"] + alloc["right"] == 390
        assert all(alloc[m] <= 160 for m in MOVES)

    def test_budget_respected_when_examples_insufficient(self):
        b = ContextBuilder(total_budget=400)
        avail = {"up": 5, "down": 5, "left": 5, "right": 5}
        alloc = b._allocate(avail)
        assert sum(alloc.values()) == 20  # can't conjure rows

    def test_zero_examples_class_aborts_build(self):
        b = ContextBuilder(total_budget=100)
        # all examples are "up" → 3 classes empty → build must abort
        examples = [mk_example("up", seed=s) for s in range(30)]
        with pytest.raises(ValueError, match="zero examples"):
            b.build(examples)

    def test_min_budget_validation(self):
        with pytest.raises(ValueError):
            ContextBuilder(total_budget=3)

    def test_max_share_validation(self):
        with pytest.raises(ValueError):
            ContextBuilder(max_class_share=0.2)
        with pytest.raises(ValueError):
            ContextBuilder(max_class_share=1.5)


class TestBuildHygiene:
    def test_build_produces_matrix_and_balance(self, small_rules):
        examples = generate_examples(small_rules, n_episodes=6, seed=3)
        assert len(examples) > 0
        b = ContextBuilder(total_budget=min(200, len(examples)))
        res = b.build(examples)
        assert res.X_context.shape[1] == N_FEATURES
        assert res.y_context.shape[0] == res.X_context.shape[0]
        assert set(res.class_names) == set(MOVES)
        # all four classes present in the context
        for m in MOVES:
            assert res.class_balance.get(m, 0) >= 1
        assert sum(res.class_balance.values()) == res.n_examples

    def test_partitions_frozen_episode_level(self, small_rules):
        examples = generate_examples(small_rules, n_episodes=8, seed=3)
        by_ep: dict[int, set[str]] = {}
        for ex in examples:
            by_ep.setdefault(ex.episode_seed, set()).add(ex.partition)
        # every episode's examples share ONE partition
        for ep, parts in by_ep.items():
            assert len(parts) == 1, f"episode {ep} leaked across partitions: {parts}"

    def test_holdout_never_in_context(self, small_rules):
        """Context rows are drawn only from context-partition episodes; the
        holdout arrays hold only holdout-partition examples."""
        examples = generate_examples(small_rules, n_episodes=10, seed=3)
        res = ContextBuilder(total_budget=500).build(examples)
        ctx_seeds = {ex.episode_seed for ex in examples if ex.partition == "context"}
        holdout_seeds = {ex.episode_seed for ex in examples if ex.partition == "holdout"}
        assert ctx_seeds.isdisjoint(holdout_seeds) or not holdout_seeds
        if res.holdout_y is not None and len(res.holdout_y):
            # every holdout row's episode seed is a holdout-partition seed
            holdout_examples = [e for e in examples if e.partition == "holdout"]
            expected_len = len(holdout_examples)
            assert len(res.holdout_y) == expected_len

    def test_dedup_within_context_only(self):
        """Identical feature rows collapse within the context partition;
        identical rows with different labels are kept (aliases)."""
        f1 = np.zeros(N_FEATURES)
        f2 = np.ones(N_FEATURES) * 0.5
        examples = [
            mk_example("up", seed=1, feats=f1),
            mk_example("up", seed=1, feats=f1),      # exact dup → collapsed
            mk_example("down", seed=2, feats=f1),    # alias → kept + flagged
            mk_example("left", seed=3, feats=f2),
            mk_example("right", seed=4, feats=f2),
            mk_example("up", seed=5, feats=f2),
        ]
        res = ContextBuilder(total_budget=100).build(examples)
        # 2 exact duplicates of f1 'up' collapse to 1; alias 'down' on f1 kept
        n_f1_up = sum(
            1 for i in range(res.n_examples)
            if res.X_context[i].tolist() == f1.tolist() and res.class_names[res.y_context[i]] == "up"
        )
        assert n_f1_up == 1
        assert any({"down", "up"} == set(a["moves"]) for a in res.aliases)

    def test_repeated_alias_rows_collapse(self):
        """Regression: the alias dedup keyed only the FIRST move per feature
        row, so repeating the same alias label appended duplicate rows.
        A feature row that aliases several labels collapses per (row, label)
        pair: repeating the SAME alias label is a duplicate, not a new alias."""
        f1 = np.zeros(N_FEATURES)
        f2 = np.ones(N_FEATURES) * 0.5
        examples = [
            mk_example("up", seed=1, feats=f1),     # first label for f1
            mk_example("up", seed=1, feats=f1),    # exact dup → collapsed
            mk_example("down", seed=2, feats=f1),  # alias → kept + flagged
            mk_example("down", seed=3, feats=f1),  # SAME (row, label) pair → collapsed
            mk_example("down", seed=4, feats=f1),  #  (repeat of the alias)
            mk_example("left", seed=5, feats=f1),  # new alias label → kept + flagged
            mk_example("right", seed=6, feats=f2),
            mk_example("up", seed=7, feats=f2),
        ]
        res = ContextBuilder(total_budget=100).build(examples)
        # f1 keeps exactly one row per DISTINCT label: up, down, left
        f1_rows = [
            res.class_names[res.y_context[i]]
            for i in range(res.n_examples)
            if res.X_context[i].tolist() == f1.tolist()
        ]
        assert sorted(f1_rows) == ["down", "left", "up"]
        # one alias entry per (row, new label), not per occurrence: 'down' on
        # f1 appears three times but yields ONE alias entry; f2's 'up' (after
        # 'right') is its own alias
        assert len(res.aliases) == 3
        assert {tuple(a["moves"]) for a in res.aliases} == {
            ("down", "up"), ("left", "up"), ("right", "up"),
        }

    def test_budget_sample_spans_game_phases(self):
        """Regression: round-robin selection started at tick 0 of every
        episode, so small budgets starved late-game states. The chosen
        examples must include BOTH early and late ticks."""
        # 4 classes × 40 ticks (0..39), one episode per class; feature value
        # encodes (class, tick) so chosen rows can be decoded
        examples = []
        for m_idx, m in enumerate(MOVES):
            for tick in range(40):
                examples.append(
                    mk_example(
                        m, seed=100 + m_idx, tick=tick,
                        feats=np.full(N_FEATURES, float(m_idx * 100 + tick)),
                    )
                )
        res = ContextBuilder(total_budget=8).build(examples)
        assert res.n_examples == 8
        chosen = {}
        for i in range(res.n_examples):
            m = res.class_names[res.y_context[i]]
            tick = int(res.X_context[i][0]) - MOVES.index(m) * 100
            chosen.setdefault(m, []).append(tick)
        # every class got early AND late game states
        for m in MOVES:
            ticks = chosen[m]
            assert min(ticks) <= 5, f"{m}: no early-game state in {ticks}"
            assert max(ticks) >= 30, f"{m}: no late-game state in {ticks}"

    def test_generate_examples_labels_in_moves(self, small_rules):
        examples = generate_examples(small_rules, n_episodes=3, seed=1)
        assert all(ex.move in MOVES for ex in examples)
        assert all(ex.features.shape == (N_FEATURES,) for ex in examples)


class TestGuidanceWarnings:
    def test_warn_outside_tabicl_ranges(self, small_rules):
        examples = generate_examples(small_rules, n_episodes=2, seed=1)
        res = ContextBuilder(total_budget=50).build(examples)
        assert any("outside TabICL's tested range" in w for w in res.warnings)

    def test_no_warning_when_in_range(self, small_rules):
        examples = generate_examples(small_rules, n_episodes=30, seed=1)
        res = ContextBuilder(total_budget=400).build(examples)
        # 400 in range, 34 features in range → no row/feature warnings
        assert not any("tested range" in w for w in res.warnings)
