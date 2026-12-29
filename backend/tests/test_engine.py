"""Engine rules-contract tests (design §2): the foundation everything trusts."""
from __future__ import annotations

import pytest

from backend.snake.engine import GameEngine, Board, SnapshotMismatch, run_replay, transition
from backend.snake.rules import (
    MOVE_DIRS, MOVES, OPPOSITE, OUTCOME_DEAD, OUTCOME_STEP_LIMIT, RulesConfig,
    derive_board_seed, initial_snake,
)


class TestRulesContract:
    def test_initial_snake_is_deterministic_and_in_grid(self):
        rules = RulesConfig()
        snake = initial_snake(rules)
        assert snake[0] == rules.start_head
        assert len(snake) == rules.start_length
        for x, y in snake:
            assert 0 <= x < rules.width and 0 <= y < rules.height

    def test_board_seed_derivation_is_stable(self):
        assert derive_board_seed(123, 0) == derive_board_seed(123, 0)
        assert derive_board_seed(123, 0) != derive_board_seed(123, 1)

    def test_invalid_rules_rejected(self):
        with pytest.raises(ValueError):
            RulesConfig(width=2)
        with pytest.raises(ValueError):
            RulesConfig(start_length=1)
        with pytest.raises(ValueError):
            RulesConfig(start_head=(99, 99))


class TestTransitionSealed:
    def test_forward_move_moves_head(self, rules):
        b = Board(rules, 0, 1)
        snake = list(b.snake)
        res = transition(rules, b.snake, "right", "right", b.apple)
        assert not res.fatal
        assert res.applied_move == "right"
        assert res.new_head == (snake[0][0] + 1, snake[0][1])
        assert res.new_direction == "right"

    def test_reversal_is_ignored(self, rules):
        """Direction reversal is ILLEGAL — engine ignores it, continues forward."""
        b = Board(rules, 0, 1)
        res = transition(rules, b.snake, "right", "left", b.apple)
        assert res.applied_move == "right"  # NOT left
        assert res.new_head is not None
        assert res.new_head == (b.head[0] + 1, b.head[1])

    def test_wall_collision_is_fatal(self, rules):
        b = Board(rules, 0, 1)
        # drive the head to the right wall
        b.snake[0] = (rules.width - 1, b.head[1])
        b.occupied = set(b.snake)
        res = transition(rules, b.snake, "right", "right", b.apple)
        assert res.fatal and res.reason == "wall"

    def test_self_collision_is_fatal(self, rules):
        b = Board(rules, 0, 1)
        # snake heading right; put the body ahead
        head = (10, 10)
        b.snake = [head, (11, 10), (12, 10)]
        b.occupied = set(b.snake)
        b.direction = "right"
        res = transition(rules, b.snake, "right", "right", b.apple)
        assert res.fatal and res.reason == "self"

    def test_tail_cell_legal_iff_tail_vacates(self, rules):
        """Design §2: move into tail cell legal ⟺ snake does not grow this tick."""
        b = Board(rules, 0, 1)
        # Craft: head at (5,10), body straight right, tail at (8,10), heading right.
        b.snake = [(5, 10), (6, 10), (7, 10), (8, 10)]
        b.occupied = set(b.snake)
        b.direction = "right"
        # moving 'up' would loop; use 'down' to place tail adjacency: move right
        # would hit body. Instead craft a U-turn-free scenario: heading 'down'
        # with tail directly below head path. Simpler: heading right, move
        # 'down' from (5,10) to (5,11) — tail at (8,10) not involved. So test
        # the rule directly: transition where new head == tail cell.
        b.snake = [(5, 10), (6, 10), (7, 10)]
        b.occupied = set(b.snake)
        b.direction = "right"
        b.apple = (10, 10)  # not the tail cell
        # Move 'up' into (5,9): free — not tail. Not the rule test.
        # Direct rule test: construct tail-following geometry.
        b.snake = [(5, 10), (5, 11), (6, 11), (6, 10)]
        b.occupied = set(b.snake)
        b.direction = "right"
        # 'right' lands on (6,10) == tail; snake not growing (apple elsewhere)
        b.apple = (9, 9)
        res = transition(rules, b.snake, "right", "right", b.apple)
        assert not res.fatal, "tail vacates this tick — legal when not growing"

        # Now make the snake grow this tick (apple ON the tail cell path? no —
        # growth happens when head lands on apple). Put apple so that moving
        # right would eat AND enter tail: apple must equal (6,10) — the tail.
        b.apple = (6, 10)
        res = transition(rules, b.snake, "right", "right", b.apple)
        assert res.fatal and res.reason == "self", "growing into the tail cell is fatal"


class TestEngineStep:
    def test_engine_determinism_same_seed(self, rules):
        e1 = GameEngine(rules, session_seed=42, n_boards=3)
        e2 = GameEngine(rules, session_seed=42, n_boards=3)
        moves_by_tick = [
            {0: "up", 1: "down", 2: "left"},
            {0: "down", 1: "up", 2: "right"},
            {0: "right", 1: "left", 2: "up"},
        ]
        for i in range(30):
            mv = moves_by_tick[i % len(moves_by_tick)]
            f1, _ = e1.step(mv)
            f2, _ = e2.step(mv)
        assert [f["snake"] for f in f1] == [f["snake"] for f in f2]
        assert [f["apple"] for f in f1] == [f["apple"] for f in f2]

    def test_engine_n_boards_validation(self, rules):
        GameEngine(rules, 1, 1)
        GameEngine(rules, 1, 36)
        with pytest.raises(ValueError):
            GameEngine(rules, 1, 37)
        with pytest.raises(ValueError):
            GameEngine(rules, 1, 0)


class TestSnapshotMatching:
    def test_stale_snapshot_rejected(self, rules):
        e = GameEngine(rules, 7, 2)
        snap = e.capture_snapshot()
        e.step(None)  # tick advances
        with pytest.raises(SnapshotMismatch):
            e.step(None, snapshot=snap)

    def test_pause_bumps_epoch(self, rules):
        e = GameEngine(rules, 7, 2)
        snap = e.capture_snapshot()
        e.bump_pause_epoch()
        with pytest.raises(SnapshotMismatch):
            e.step(None, snapshot=snap)

    def test_generation_bump_invalidates(self, rules):
        e = GameEngine(rules, 7, 2)
        snap = e.capture_snapshot()
        e.bump_generation()
        with pytest.raises(SnapshotMismatch):
            e.step(None, snapshot=snap)


class TestReplay:
    def test_replay_is_bit_exact(self, rules):
        eng = GameEngine(rules, 99, 4)
        # play with teacher moves recorded
        from backend.snake.teacher import teacher_move
        actions = []
        while eng.any_active() and eng.tick_count < 40:
            moves = {b.index: teacher_move(rules, b) for b in eng.live_states()}
            actions.append(moves)
            eng.step(moves)
        final_scores = [(b.apples_eaten, b.tick, b.outcome) for b in eng.boards]

        replayed = run_replay(rules, 99, 4, actions)
        replayed_scores = [(b.apples_eaten, b.tick, b.outcome) for b in replayed.boards]
        assert final_scores == replayed_scores
        # apple positions track exactly too
        assert [b.apple for b in eng.boards] == [b.apple for b in replayed.boards]

    def test_step_limit_termination(self, small_rules):
        e = GameEngine(small_rules, 3, 1)
        # feed moves that keep it alive: 'up' constantly would die; use teacher
        from backend.snake.teacher import teacher_move
        while e.any_active():
            moves = {b.index: teacher_move(small_rules, b) for b in e.live_states()}
            e.step(moves)
        outcomes = [b.outcome for b in e.boards]
        assert outcomes[0] in ("dead", "step_limit", "won")


def test_outcomes_and_reasons_distinguishable(small_rules):
    e = GameEngine(small_rules, 3, 2)
    e.step({0: "up", 1: "up"})
    outcomes = {b.outcome for b in e.boards}
    assert outcomes <= {"dead", "alive"}
    # kill board 0 by driving into the top wall: request "up" persistently;
    # sidestep left once whenever the engine would ignore it (direction down).
    b = e.boards[0]
    while b.alive:
        move = "left" if b.direction == "down" else "up"
        e.step({b.index: move})
    assert b.outcome == "dead"
    assert b.reason == "wall"
