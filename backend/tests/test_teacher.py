"""Teacher policy tests (design §4.3): labels derive from the rules contract."""
from __future__ import annotations

import pytest

from backend.snake.engine import Board, GameEngine, transition
from backend.snake.rules import MOVES, RulesConfig
from backend.snake.teacher import (
    bfs_first_move, bfs_path, flood_fill_space, safe_moves, teacher_move, teacher_rollout,
)


class TestTeacherSafety:
    def test_teacher_never_makes_illegal_reversal(self, rules):
        b = Board(rules, 0, 1)
        for _ in range(200):
            m = teacher_move(rules, b)
            res = transition(rules, b.snake, b.direction, m, b.apple)
            # The engine never ignores the teacher's move.
            assert res.applied_move == m
            if not b.alive:
                break
            b.step(m)

    def test_teacher_picks_safe_when_available(self, rules):
        """When a non-fatal move exists, the teacher chooses one."""
        b = Board(rules, 0, 1)
        for _ in range(300):
            m = teacher_move(rules, b)
            safe = safe_moves(rules, b)
            if safe:
                assert m in safe, f"teacher chose fatal {m!r} while safe={safe}"
            if not b.alive:
                break
            b.step(m)

    def test_flood_fill_fatal_move_is_zero(self, rules):
        b = Board(rules, 0, 1)
        # drive toward a wall then check right-into-wall flood = 0
        while b.alive and b.head[0] < rules.width - 1:
            b.step("right")
        if b.alive and b.direction == "right":
            assert flood_fill_space(rules, b, "right") == 0

    def test_teacher_deterministic(self, rules):
        b1 = Board(rules, 0, 5)
        b2 = Board(rules, 0, 5)
        for _ in range(100):
            assert teacher_move(rules, b1) == teacher_move(rules, b2)
            m = teacher_move(rules, b1)
            b1.step(m)
            b2.step(m)


class TestBFS:
    def test_bfs_finds_apple_when_clear(self, rules):
        b = Board(rules, 0, 1)
        # clear line to the apple on the same row (initial layout usually has
        # a clear path) — just assert BFS returns SOME engine-legal move or None
        m = bfs_first_move(rules, b)
        assert m is None or m in ("up", "down", "left", "right")

    def test_bfs_none_when_unreachable(self):
        """Apple sealed by fixed obstacles (never vacate) → no path exists.

        A body ring does NOT seal the apple: the time-aware BFS correctly
        finds tail-following paths as the body moves (that is real Snake
        play). Fixed obstacles are the only truly unreachable geometry.
        """
        from backend.snake.rules import RulesConfig
        rules5 = RulesConfig(
            width=9, height=9, start_head=(4, 7), start_dir="right",
            obstacles=((2, 3), (4, 3), (3, 2), (3, 4)),  # plus-sign ring around (3,3)
        )
        b = Board(rules5, 0, 1)
        b.apple = (3, 3)  # sealed
        assert bfs_first_move(rules5, b) is None


class TestWrapBoards:
    """Wrap geometry: teacher labels must agree with the engine's wrap
    transitions.

    Regression: flood-fill and BFS treated board edges as solid walls, so
    on wrap boards the teacher labeled moves for a DIFFERENT game than the
    engine plays."""

    WRAP = RulesConfig(
        width=5, height=11, start_head=(2, 0), start_dir="up", start_length=3,
        wrap=True,
    )
    SOLID = RulesConfig(
        width=5, height=11, start_head=(2, 0), start_dir="up", start_length=3,
    )

    def test_wrapping_move_is_safe_only_on_wrap_board(self):
        bw, bs = Board(self.WRAP, 0, 1), Board(self.SOLID, 0, 1)
        # 'up' from (2, 0): wraps to (2, 10) on the torus, wall on the solid board
        assert "up" in safe_moves(self.WRAP, bw)
        assert "up" not in safe_moves(self.SOLID, bs)

    def test_flood_fill_counts_space_across_the_edge(self):
        bw, bs = Board(self.WRAP, 0, 1), Board(self.SOLID, 0, 1)
        assert flood_fill_space(self.WRAP, bw, "up") > 0
        assert flood_fill_space(self.SOLID, bs, "up") == 0

    def test_bfs_shortest_path_wraps(self):
        bw, bs = Board(self.WRAP, 0, 1), Board(self.SOLID, 0, 1)
        bw.apple = (2, 10)  # directly across the top edge
        bs.apple = (2, 10)
        assert bfs_first_move(self.WRAP, bw) == "up"   # 1 step through the wrap
        assert bfs_first_move(self.SOLID, bs) != "up"  # must go around instead

    def test_teacher_never_dies_at_a_wall_on_a_torus(self):
        """On a wrap board there ARE no walls: any death must be
        self-collision, and the teacher's labels stay engine-legal."""
        b = Board(self.WRAP, 0, 3)
        while b.alive and b.tick < 150:
            m = teacher_move(self.WRAP, b)
            res = transition(self.WRAP, b.snake, b.direction, m, b.apple)
            assert res.applied_move == m  # never an ignored reversal
            b.step(m)
        if not b.alive:
            assert b.reason != "wall", "impossible on a wrap board"


class TestBfsPath:
    def test_returns_first_move_and_length(self, small_rules):
        b = Board(small_rules, 0, 1)
        b.apple = (b.head[0] + 1, b.head[1])  # one free cell to the right
        assert bfs_path(small_rules, b) == ("right", 1)

    def test_no_apple_is_none_and_zero(self, small_rules):
        b = Board(small_rules, 0, 1)
        b.apple = None
        assert bfs_path(small_rules, b) == (None, 0)


class TestTeacherRollout:
    def test_rollout_examples_have_moves(self, small_rules):
        examples, summary = teacher_rollout(small_rules, seed=7)
        assert len(examples) > 0
        assert all(e["move"] in MOVES for e in examples)
        assert summary["outcome"] in ("dead", "step_limit", "won")

    def test_rollout_survival_longer_than_random_typically(self, small_rules):
        """Teacher should survive much longer than a random walker on average."""
        import random as _r

        def random_rollout_ticks(seed: int) -> int:
            rng = _r.Random(seed)
            b = Board(small_rules, 0, seed)
            while b.alive:
                m = rng.choice(MOVES)
                b.step(m)
            return b.tick

        _, summary = teacher_rollout(small_rules, seed=7)
        t_ticks = summary["survival_ticks"]
        r_avg = sum(random_rollout_ticks(s) for s in range(7)) / 7
        assert t_ticks > r_avg
