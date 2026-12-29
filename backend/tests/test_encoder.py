"""Encoder tests (design §4.2): schema v1, leak-proof, deterministic."""
from __future__ import annotations

import numpy as np

from backend.snake.engine import Board
from backend.snake.encoder import FEATURES_V1, N_FEATURES, SCHEMA_VERSION, encode_state, encode_states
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
