"""Reproduce the README's measured results table (design §1.4/§4.8 suite).

Hermetic and reproducible: provisions a FRESH context with pinned generation
args into a scratch data dir (never touches ./data), drives the real app
in-process over ASGI — warms the KV cache on a paused 1-board session, runs
the fixed-seed leaderboard suite, measures holdout teacher-agreement accuracy,
and collects clean tick latency for the arena's headline 36-board config.
Prints a markdown table and writes a full JSON report.

Usage:
    uv run python scripts/bench_suite.py                 # full run (downloads
                                                          # the TabICLv2
                                                          # checkpoint once,
                                                          # ~110 MB)
    uv run python scripts/bench_suite.py --skip-model    # baselines only
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# piped stdout is block-buffered — a killed run would lose every stage print.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed-suite", type=int, default=7, help="fixed suite seed (same boards for every policy)")
    p.add_argument("--n-boards", type=int, default=36)
    p.add_argument("--max-ticks", type=int, default=200)
    p.add_argument("--episodes", type=int, default=200, help="teacher episodes for the fresh context")
    p.add_argument("--budget", type=int, default=4000, help="context row budget")
    p.add_argument("--generation-seed", type=int, default=0)
    p.add_argument("--session-seed", type=int, default=42, help="session seed → warm-estimator seed (reproducibility)")
    p.add_argument("--n-estimators", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--holdout-max", type=int, default=4096, help="seeded holdout subsample for the accuracy metric")
    p.add_argument("--latency-boards", type=int, default=36)
    p.add_argument("--latency-seconds", type=float, default=10.0)
    p.add_argument("--skip-model", action="store_true", help="no context, no model — random/teacher baselines only")
    p.add_argument("--data-dir", type=str, default=None, help="scratch data dir (default: fresh temp dir, kept)")
    p.add_argument("--reuse-context", action="store_true",
                   help="skip provisioning; reuse the most recent context in --data-dir")
    p.add_argument("--context-id", type=str, default=None,
                   help="with --reuse-context: a specific context id from --data-dir")
    return p.parse_args()


def _cpu_label() -> str:
    try:
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except OSError:
        pass
    return sys.platform


async def _holdout_accuracy(app_module, ctx_record: dict,
                            n_estimators: int, temperature: float, holdout_max: int) -> dict | None:
    """Teacher-agreement on held-out states: TabICL argmax vs the true teacher
    label, with the holdout's own majority label as the baseline. Predictions
    go through the dedicated model thread (MPS serialization) in batches."""
    import numpy as np

    from backend.snake.rules import MOVES
    from backend.snake.tabicl_runner import run_model_call, warm_context_version

    data = np.load(ctx_record["storage_uri"])
    if "holdout" not in data.files or data["holdout"].shape[0] == 0:
        return None
    xh, yh = data["holdout"], data["holdout_y"]
    if holdout_max < len(xh):
        # seeded subsample — deterministic, documented in the report
        rng = np.random.default_rng(0)
        pick = np.sort(rng.choice(len(xh), size=holdout_max, replace=False))
        xh, yh = xh[pick], yh[pick]
    true_moves = [MOVES[int(i)] for i in yh]

    counts: dict[str, int] = {}
    for m in true_moves:
        counts[m] = counts.get(m, 0) + 1
    majority_move, majority_n = max(counts.items(), key=lambda kv: kv[1])

    warm_key = warm_context_version(ctx_record["id"], n_estimators, temperature)
    warm = app_module.worker.registry.get(warm_key)
    if warm is None:
        return None
    classes = [str(c) for c in warm.estimator.classes_]

    def _predict(batch):
        return np.asarray(warm.estimator.predict_proba(batch))

    t0 = time.perf_counter()
    preds: list[str] = []
    for i in range(0, len(xh), 512):
        proba = await run_model_call(_predict, xh[i:i + 512])
        preds.extend(classes[j] for j in proba.argmax(axis=1))
    elapsed = time.perf_counter() - t0

    hits = sum(p == t for p, t in zip(preds, true_moves))
    return {
        "n_states": len(true_moves),
        "subsampled_from": ctx_record["holdout_size"],
        "tabicl_accuracy": hits / len(true_moves),
        "majority_move": majority_move,
        "majority_accuracy": majority_n / len(true_moves),
        "predict_seconds": round(elapsed, 2),
    }


def _print_table(report: dict) -> None:
    rows = report["leaderboard"]
    if not rows:
        print("\n(no leaderboard rows)")
        return

    def spread(vals: list[int]):
        mean = statistics.fmean(vals)
        half = (1.96 * statistics.stdev(vals) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        q1, _med, q3 = statistics.quantiles(vals, n=4, method="inclusive")
        return mean, half, _med, q1, q3

    print("\n| policy | apples, mean [95% CI] | apples, median (IQR) | survival, mean | dead / limit / won |")
    print("|---|---|---|---|---|")
    for r in rows:
        mean, half, med, q1, q3 = spread(r["apples_per_board"])
        o = r["outcomes"]
        ctx = f" @{r['context_id'][:8]}" if r.get("context_id") else ""
        print(f"| {r['policy']}{ctx} | {mean:.2f} ±{half:.2f} | {med:.1f} ({q1:.1f}–{q3:.1f}) "
              f"| {statistics.fmean(r['survival_per_board']):.1f} | {o['dead']} / {o['step_limit']} / {o['won']} |")

    h = report.get("holdout")
    if h:
        print(f"\nholdout teacher-agreement: TabICL {h['tabicl_accuracy'] * 100:.1f}% vs majority "
              f"'{h['majority_move']}' {h['majority_accuracy'] * 100:.1f}% over {h['n_states']} states "
              f"(from {h['subsampled_from']} holdout rows, {h['predict_seconds']}s of prediction)")
    lat = report.get("latency")
    if lat:
        tl = lat["tick_latency_ms"]
        print(f"tick latency, {lat['n_boards']} boards @ 8 tps (actual {lat['actual_tps']}): "
              f"p50 {tl['p50']} ms · p95 {tl['p95']} ms · p99 {tl['p99']} ms over {lat['ticks']} ticks "
              f"(budget {lat['budget_ms']} ms, violations {lat['violations']})")


async def main() -> None:
    args = _parse_args()
    data_dir = args.data_dir or tempfile.mkdtemp(prefix="tabsnake-bench-")
    # every backend process below (provision + the in-process app) must see
    # the same hermetic data dir — set BEFORE importing backend modules.
    os.environ["SNAKE_DATA_DIR"] = data_dir
    print(f"scratch data dir (kept): {data_dir}")

    ctx_record: dict | None = None
    if args.reuse_context:
        records = json.loads((Path(data_dir) / "storage" / "contexts.json").read_text())
        recs = records if isinstance(records, list) else list(records.values())
        if not recs:
            raise SystemExit("--reuse-context: no contexts in the data dir — drop the flag to provision one")
        if args.context_id:
            ctx_record = next((r for r in recs if r["id"] == args.context_id), None)
            if ctx_record is None:
                raise SystemExit(f"context {args.context_id} not found in the data dir")
        else:
            ctx_record = recs[-1]
        print(f"reusing context {ctx_record['id']} — {ctx_record['n_examples']} rows")
    elif not args.skip_model:
        print(f"provisioning fresh context: {args.episodes} episodes, budget {args.budget}, "
              f"seed {args.generation_seed}…")
        t0 = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(REPO_ROOT / "scripts" / "provision.py"),
            "--episodes", str(args.episodes), "--budget", str(args.budget),
            "--seed", str(args.generation_seed),
            cwd=str(REPO_ROOT),
        )
        if await proc.wait() != 0:
            raise SystemExit("provision failed")
        print(f"provision done in {time.perf_counter() - t0:.1f}s")
        records = json.loads((Path(data_dir) / "storage" / "contexts.json").read_text())
        recs = records if isinstance(records, list) else list(records.values())
        ctx_record = recs[-1]
        print(f"context {ctx_record['id']} — {ctx_record['n_examples']} rows, "
              f"holdout {ctx_record['holdout_size']}, rules {ctx_record.get('rules_config')}")

    # import AFTER SNAKE_DATA_DIR is set — app.py builds its storage at import
    import httpx

    from backend import app as app_module
    from backend.snake.inference import PINNED_CLASSIFIER_CKPT, TABICL_HF_REPO, runtime_info

    if ctx_record is not None:
        # prefetch the checkpoint explicitly: its one-time download cost is
        # then visible (and cached) instead of hiding inside session start
        t0 = time.perf_counter()
        from huggingface_hub import hf_hub_download

        hf_hub_download(repo_id=TABICL_HF_REPO, filename=PINNED_CLASSIFIER_CKPT)
        print(f"checkpoint ready ({PINNED_CLASSIFIER_CKPT}) in {time.perf_counter() - t0:.1f}s "
              f"(cached after the first run)")

    runtime = runtime_info()
    meta = {
        "cpu": _cpu_label(), "device": runtime.get("device"), "device_label": runtime.get("device_label"),
        "tabicl_version": runtime.get("tabicl_version"), "checkpoint": runtime.get("checkpoint"),
        "seed_suite": args.seed_suite, "n_boards": args.n_boards, "max_ticks": args.max_ticks,
        "context_id": ctx_record["id"] if ctx_record else None,
        "context_rows": ctx_record["n_examples"] if ctx_record else 0,
        "episodes": args.episodes, "budget": args.budget, "generation_seed": args.generation_seed,
        "session_seed": args.session_seed, "n_estimators": args.n_estimators,
        "temperature": args.temperature, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    print(json.dumps(meta, indent=2))
    report: dict = {"meta": meta, "leaderboard": [], "errors": [], "holdout": None, "latency": None}

    # generous read timeout: the TabICL suite at default config (3 policies ×
    # 36 boards × ≤200 ticks, each tick an n_estimators=8 batched predict on
    # MPS) can run past 15 minutes — nothing else bounds the endpoint
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_module.app), base_url="http://bench", timeout=3600.0
    ) as client:
        warm_session: str | None = None
        if ctx_record is not None:
            # Warm the KV cache on a 1-board session, then PAUSE the live
            # loop — the leaderboard below must have the model thread to
            # itself. The session seed pins the warm estimator's seed.
            print("warming the KV cache (a first run also downloads the ~110 MB checkpoint)…")
            t0 = time.perf_counter()
            r = await client.post(
                f"/api/v1/sessions?context_id={ctx_record['id']}&policy=assisted&n_boards=1"
                f"&ticks_per_second=8&seed={args.session_seed}"
                f"&n_estimators={args.n_estimators}&temperature={args.temperature}"
            )
            r.raise_for_status()
            warm_session = r.json()["session"]["id"]
            print(f"warm context ready in {time.perf_counter() - t0:.1f}s (session {warm_session[:8]})")
            await client.post(f"/api/v1/sessions/{warm_session}/control?action=pause")

        t0 = time.perf_counter()
        r = await client.get(
            f"/api/v1/leaderboard?seed_suite={args.seed_suite}"
            f"&n_boards={args.n_boards}&max_ticks={args.max_ticks}"
        )
        r.raise_for_status()
        body = r.json()
        report["leaderboard"] = body["leaderboard"]
        report["errors"] = body["errors"]
        print(f"leaderboard: {len(body['leaderboard'])} rows in {time.perf_counter() - t0:.1f}s, "
              f"{len(body['errors'])} error(s)")
        for e in body["errors"]:
            print(f"  ! {e}")

        if ctx_record is not None:
            report["holdout"] = await _holdout_accuracy(
                app_module, ctx_record, args.n_estimators, args.temperature, args.holdout_max
            )

            # Clean tick latency for the arena's headline config. Same
            # context + inference config → same warm-registry key → the
            # model is already fit; nothing else touches the model thread.
            r = await client.post(
                f"/api/v1/sessions?context_id={ctx_record['id']}&policy=assisted"
                f"&n_boards={args.latency_boards}&ticks_per_second=8&seed={args.session_seed}"
                f"&n_estimators={args.n_estimators}&temperature={args.temperature}"
            )
            r.raise_for_status()
            lat_session = r.json()["session"]["id"]
            print(f"latency session {lat_session[:8]} up — collecting {args.latency_seconds}s…")
            await asyncio.sleep(args.latency_seconds)
            await client.post(f"/api/v1/sessions/{lat_session}/control?action=pause")
            s = (await client.get(f"/api/v1/sessions/{lat_session}")).json()["session"]
            m = s["metrics"]
            report["latency"] = {
                "n_boards": args.latency_boards, "target_tps": 8.0,
                "actual_tps": s["state"]["actual_tps"], "ticks": m["ticks_total"],
                "tick_latency_ms": m["tick_latency_ms"], "tick_phases_ms": m["tick_phases_ms"],
                "budget_ms": m["slo"]["tick_budget_ms"], "violations": m["slo"]["violations"],
                "batch_size_avg": m["batch_size_avg"],
            }
            await client.post(f"/api/v1/sessions/{lat_session}/control?action=stop")
            if warm_session is not None:
                await client.post(f"/api/v1/sessions/{warm_session}/control?action=stop")

    _print_table(report)
    out = Path(data_dir) / "bench_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nfull JSON report: {out}")


if __name__ == "__main__":
    asyncio.run(main())
