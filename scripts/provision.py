"""Provision the default teacher-label context (offline, one-time).

Generates diverse teacher episodes, assembles the 4-class-budgeted context,
persists the artifact under data/artifacts/contexts/<id>/, and registers the
ContextRecord in the JSON store. Subsequent sessions reference this context.

Usage:
    uv run python scripts/provision.py [--episodes 200] [--budget 4000] [--seed 0]
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import get_settings  # noqa: E402
from backend.snake.context import ContextBuilder, generate_examples  # noqa: E402
from backend.snake.encoder import N_FEATURES, SCHEMA_VERSION  # noqa: E402
from backend.snake.inference import (  # noqa: E402
    PINNED_CLASSIFIER_CKPT, PINNED_TABICL_VERSION, runtime_info,
)
from backend.snake.rules import RulesConfig  # noqa: E402
from backend.storage.factory import build_storage  # noqa: E402
from backend.storage.models import ContextRecord, new_id, now_iso  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser(description="Provision the default TabICL Snake context")
    parser.add_argument("--episodes", type=int, default=200, help="teacher episodes to simulate")
    parser.add_argument("--budget", type=int, default=4000, help="total context row budget")
    parser.add_argument("--seed", type=int, default=0, help="generation seed")
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--height", type=int, default=20)
    parser.add_argument("--step-limit", type=int, default=500)
    args = parser.parse_args()

    settings = get_settings()
    storage = build_storage()
    rules = RulesConfig(width=args.width, height=args.height, step_limit=args.step_limit)

    print(f"Generating {args.episodes} teacher episodes on "
          f"{rules.width}×{rules.height} (seed={args.seed})…")
    t0 = time.perf_counter()

    def progress(done: int, total: int) -> None:
        if done % 20 == 0 or done == total:
            pct = done / total * 100
            print(f"  episodes {done}/{total} ({pct:.0f}%)", flush=True)

    examples = generate_examples(rules, n_episodes=args.episodes, seed=args.seed,
                                 progress_cb=progress)
    t_gen = time.perf_counter() - t0
    print(f"  → {len(examples)} examples in {t_gen:.1f}s")

    print("Building context (4-class budget, dedup within partition, alias flags)…")
    builder = ContextBuilder(total_budget=args.budget)
    res = builder.build(examples)
    print(f"  → {res.n_examples} context rows, balance={res.class_balance}")
    if res.warnings:
        for w in res.warnings:
            print(f"  ⚠ {w}")
    print(f"  → partitions: {res.partitions}")

    ctx_id = new_id()
    uri = storage.artifacts.save_npz(
        f"contexts/{ctx_id}/context",
        X_context=res.X_context, y_context=res.y_context,
        holdout=res.holdout if res.holdout is not None else __import__("numpy").zeros((0, N_FEATURES)),
        holdout_y=res.holdout_y if res.holdout_y is not None else __import__("numpy").zeros(0, dtype="int64"),
        calibration=res.calibration if res.calibration is not None else __import__("numpy").zeros((0, N_FEATURES)),
        calibration_y=res.calibration_y if res.calibration_y is not None else __import__("numpy").zeros(0, dtype="int64"),
    )
    runtime = runtime_info()
    record = ContextRecord(
        id=ctx_id,
        schema_version=res.schema_version,
        strategy=res.strategy,
        n_examples=res.n_examples,
        n_features=N_FEATURES,
        class_balance=res.class_balance,
        storage_uri=uri,
        built_at=now_iso(),
        warnings=res.warnings,
        aliases=res.aliases,
        partitions=res.partitions,
        holdout_size=int(len(res.holdout_y)) if res.holdout_y is not None else 0,
        calibration_size=int(len(res.calibration_y)) if res.calibration_y is not None else 0,
        tabicl_version=PINNED_TABICL_VERSION,
        checkpoint=PINNED_CLASSIFIER_CKPT,
        device=runtime["device"],
    )
    await storage.repo.save_context(record)
    print(f"\nContext ready: id={ctx_id}")
    print(f"  artifact: {uri}")
    print(f"  schema={SCHEMA_VERSION}, features={N_FEATURES}, "
          f"rows={res.n_examples}, tabicl={PINNED_TABICL_VERSION}")
    print(f"  device={runtime['device']} ({runtime['device_label']})")
    print("\nStart a session:")
    print(f"  POST /api/v1/sessions?context_id={ctx_id}&policy=assisted&n_boards=36")


if __name__ == "__main__":
    asyncio.run(main())
