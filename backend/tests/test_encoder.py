"""Encoder tests (design §4.2): schema v1, leak-proof, deterministic."""
from __future__ import annotations

import numpy as np

from backend.snake.engine import Board
from backend.snake.encoder import FEATURES_V1, N_FEATURES, SCHEMA_VERSION, encode_state, encode_states
from backend.snake.rules import RulesConfig
from backend.snake.teacher import teacher_move


class TestSchema:
    def test_schema_v1_shape(self):
        assert SCHEMA_VERSION == "v1"
        # ~25–35 numerical columns (design §4.2)
        assert 25 <= N_FEATURES <= 35, N_FEATURES
        assert N_FEATURES == len(FEATURES_V1)

    def test_feature_names_unique(self):
        assert len(set(FEATURES_V1)) == len(FEATURES_V1)


class TestEncoding:
    def test_encode_state_keys_match_schema(self, rules):
        b = Board(rules, 0, 1)
        row = encode_state(rules, b)
        assert set(row.keys()) == set(FEATURES_V1)
        for v in row.values():
            assert np.isfinite(v), "no NaN/inf features"

    def test_features_normalized_bounded(self, rules):
        b = Board(rules, 0, 1)
        # play a while to vary the state
        for _ in range(50):
            if not b.alive:
                break
            b.step(teacher_move(rules, b))
        row = encode_state(rules, b)
        for name in ("head_x", "head_y", "apple_dx", "apple_dy", "body_length",
                     "tail_x", "tail_y", "flood_ahead", "path_len"):
            assert -1.0 <= row[name] <= 1.0, (name, row[name])

    def test_danger_uses_engine_transition(self, rules):
        """danger_ahead must equal the engine's own transition verdict."""
        from backend.snake.engine import transition
        from backend.snake.rules import MOVE_DIRS
        b = Board(rules, 0, 1)
        for _ in range(30):
            if not b.alive:
                break
            row = encode_state(rules, b)
            # figure the "ahead" move from _REL_FRAME via direction
            from backend.snake.encoder import _REL_FRAME
            ahead = _REL_FRAME[b.direction][0]
            fatal = transition(rules, b.snake, b.direction, ahead, b.apple).fatal
            assert row["danger_ahead"] == float(fatal)
            b.step(teacher_move(rules, b))

    def test_encoder_deterministic(self, rules):
        b1 = Board(rules, 0, 9)
        b2 = Board(rules, 0, 9)
        for _ in range(20):
            r1, r2 = encode_state(rules, b1), encode_state(rules, b2)
            assert r1 == r2
            m = teacher_move(rules, b1)
            b1.step(m)
            b2.step(m)

    def test_encode_states_matrix_shape(self, rules):
        from backend.snake.engine import GameEngine
        e = GameEngine(rules, 5, 4)
        boards = e.live_states()
        X, ids = encode_states(rules, boards)
        assert X.shape == (4, N_FEATURES)
        assert ids == [0, 1, 2, 3]
        assert np.isfinite(X).all()

    def test_no_future_leakage_by_construction(self, rules):
        """Features are functions of the CURRENT board only: changing the RNG
        (hence future food) must not change the encoding of the same state."""
        b1 = Board(rules, 0, 1)
        b2 = Board(rules, 0, 2)  # different seed → different future apples
        # force identical visible state
        b2.snake = list(b1.snake)
        b2.occupied = set(b1.occupied)
        b2.direction = b1.direction
        b2.apple = b1.apple
        b2.apples_eaten = b1.apples_eaten
        b2.steps_since_apple = b1.steps_since_apple
        assert encode_state(rules, b1) == encode_state(rules, b2)


class TestWrapEncoding:
    """Regression: occ_* and wall features treated edges as walls even on
    wrap boards, disagreeing with the engine's torus transitions."""

    WRAP = RulesConfig(
        width=5, height=11, start_head=(2, 0), start_dir="up", start_length=3,
        wrap=True,
    )
    SOLID = RulesConfig(
        width=5, height=11, start_head=(2, 0), start_dir="up", start_length=3,
    )

    def test_wall_features_read_no_wall_on_torus(self):
        bw, bs = Board(self.WRAP, 0, 1), Board(self.SOLID, 0, 1)
        row_w = encode_state(self.WRAP, bw)
        row_s = encode_state(self.SOLID, bs)
        # head starts adjacent to the top wall: ≈0 on the solid board,
        # maximum distance on the torus (no walls exist)
        assert row_s["wall_up"] < 0.2
        for k in ("wall_up", "wall_down", "wall_left", "wall_right"):
            assert row_w[k] == 1.0

    def test_occ_wraps_to_opposite_edge(self):
        bw, bs = Board(self.WRAP, 0, 1), Board(self.SOLID, 0, 1)
        row_w = encode_state(self.WRAP, bw)
        row_s = encode_state(self.SOLID, bs)
        # north neighbor of head (2, 0) wraps to (2, 10): free there → 0.0;
        # on the solid board it is the wall → 1.0
        assert row_w["occ_n"] == 0.0
        assert row_s["occ_n"] == 1.0

    def test_occ_wrapped_cell_sees_the_body(self):
        b = Board(self.WRAP, 0, 1)
        b.occupied.add((2, 10))  # what the wrap lands on
        row = encode_state(self.WRAP, b)
        assert row["occ_n"] == 1.0

    def test_path_len_shorter_through_wrap(self):
        from backend.snake.teacher import bfs_path

        bw, bs = Board(self.WRAP, 0, 1), Board(self.SOLID, 0, 1)
        bw.apple = (2, 10)  # directly across the top edge
        bs.apple = (2, 10)
        assert bfs_path(self.WRAP, bw) == ("up", 1)  # 1 step through the wrap
        first, length = bfs_path(self.SOLID, bs)
        assert first != "up"  # must go around instead
        assert length > 1

    def test_no_path_means_both_features_agree(self):
        from backend.snake.teacher import bfs_path

        rules = RulesConfig(
            width=5, height=5, start_head=(2, 2), start_length=3, step_limit=60,
            obstacles=((0, 1), (1, 1), (2, 1), (3, 1), (4, 1)),
        )
        b = Board(rules, 0, 1)
        b.apple = (2, 0)  # walled off behind the obstacle row
        assert bfs_path(rules, b) == (None, 0)
        row = encode_state(rules, b)
        assert row["path_to_apple_exists"] == 0.0
        assert row["path_len"] == 1.0  # n_cells / n_cells — the "no path" sentinel


class TestPathSignal:
    """Regression: path_len came from a second, legality-blind BFS whose
    shortest path could start with an engine-ignored reversal — straight
    through the snake's own neck — while path_to_apple_exists (from the
    legal BFS) reported a different, longer route. ONE BFS now feeds both
    features, so they can never disagree."""

    def test_path_len_counts_only_engine_legal_paths(self):
        rules = RulesConfig(width=5, height=5, start_head=(2, 2), start_length=2, step_limit=60)
        b = Board(rules, 0, 1)
        b.apple = b.snake[1]  # the apple sits on the neck cell, directly behind the head
        row = encode_state(rules, b)
        assert row["path_to_apple_exists"] == 1.0
        # The neck shortcut is 1 step but is an engine-ignored reversal: the
        # legal path goes around (>= 2 steps). The old code reported 1.
        assert row["path_len"] * rules.n_cells >= 2.0
