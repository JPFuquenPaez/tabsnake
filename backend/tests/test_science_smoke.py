"""Science smoke test (design §4.8): TabICL imitates the teacher or we know why.

Slow-marked: downloads/loads the pinned checkpoint (~110MB, cached after
first run) and runs a real fit + predict on MPS/CPU.

Assertions:
- fit succeeds on the 4-class context
- predict_proba returns all four moves in classes_
- holdout accuracy vs teacher labels BEATS the majority baseline
  (a random/majority-level model would mean the schema or context is broken)
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.slow

from backend.snake.context import ContextBuilder, generate_examples  # noqa: E402
from backend.snake.inference import PINNED_CLASSIFIER_CKPT  # noqa: E402
from backend.snake.rules import MOVES, RulesConfig  # noqa: E402


@pytest.fixture(scope="module")
def built_context():
    rules = RulesConfig(width=12, height=12, step_limit=200)
    examples = generate_examples(rules, n_episodes=25, seed=42)
    return ContextBuilder(total_budget=1000).build(examples)


@pytest.fixture(scope="module")
def warm_estimator(built_context):
    from tabicl import TabICLClassifier

    est = TabICLClassifier(
        n_estimators=4,          # fewer members: smoke-test speed
        kv_cache=True,
        random_state=42,
        allow_auto_download=True,
        checkpoint_version=PINNED_CLASSIFIER_CKPT,
    )
    # FIT with move-name labels — classes_ must BE the four moves (design §1.2:
    # the app's class mapping is the typing layer, validated at prepare time).
    y_names = [MOVES[int(i)] for i in built_context.y_context]
    est.fit(built_context.X_context, y_names)
    return est


class TestTabICLSmoke:
    def test_classes_are_all_four_moves(self, warm_estimator):
        classes = [str(c) for c in warm_estimator.classes_]
        assert set(classes) == set(MOVES)

    def test_predict_proba_shape_and_normalized(self, warm_estimator, built_context):
        Xh = built_context.holdout
        if Xh is None or len(Xh) == 0:
            pytest.skip("no holdout rows generated")
        proba = np.asarray(warm_estimator.predict_proba(Xh))
        assert proba.shape == (len(Xh), 4)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        assert (proba >= 0).all()

    def test_beats_majority_baseline(self, warm_estimator, built_context):
        """The core science hypothesis: the schema distinguishes the teacher's
        choices better than class priors alone (design §1.3)."""
        Xh, yh = built_context.holdout, built_context.holdout_y
        if Xh is None or len(Xh) < 30:
            pytest.skip("holdout too small for a meaningful accuracy test")
        proba = np.asarray(warm_estimator.predict_proba(Xh))
        pred = proba.argmax(axis=1)
        # map argmax positions through classes_
        classes = [str(c) for c in warm_estimator.classes_]
        pred_moves = [classes[i] for i in pred]
        true_moves = [MOVES[i] for i in yh]
        acc = sum(p == t for p, t in zip(pred_moves, true_moves)) / len(true_moves)

        # majority baseline: most common teacher move in the CONTEXT
        from collections import Counter

        ctx_moves = [MOVES[i] for i in built_context.y_context]
        majority = Counter(ctx_moves).most_common(1)[0][0]
        maj_acc = sum(t == majority for t in true_moves) / len(true_moves)

        print(f"\nTabICL holdout acc={acc:.3f} vs majority={maj_acc:.3f}")
        assert acc > maj_acc, (
            f"TabICL accuracy {acc:.3f} did not beat majority {maj_acc:.3f} — "
            "the lossy schema may not distinguish teacher choices (see design §4.8 A/B)"
        )
