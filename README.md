# TabICL-Powered Snake — System One Game Decider

[![CI](https://github.com/JPFuquenPaez/tabsnake/actions/workflows/ci.yml/badge.svg)](https://github.com/JPFuquenPaez/tabsnake/actions/workflows/ci.yml)

A web application where TabICL (an open tabular foundation model) plays Snake — one board
or 36 in parallel — by encoding each board state as one lossy tabular row and returning a
typed move decision (up / down / left / right) with class probabilities.

The approach is **supervised imitation of a heuristic teacher**: TabICL learns to imitate an
expert policy (BFS-to-apple + flood-fill survival) from labeled (state, move) examples.
It is not reinforcement learning and not native planning. Probabilities estimate the
**teacher's action label** — never survival or apple-eating odds.

Full design: [`System Design  TabICL-Powered Snake — System One Game Decider.md`](./System%20Design%20%20TabICL-Powered%20Snake%20—%20System%20One%20Game%20Decider.md)

## Quick start

Requirements: `uv`, Node ≥ 20.

```bash
# Backend deps (+ dev/science groups)
uv sync --group dev --group science

# Provision the default teacher-label context (~1-2 min: episode simulation)
uv run python scripts/provision.py

# Start the API (checkpoints auto-download on first inference, ~110MB)
uv run python -m backend.main

# Frontend (separate shell)
cd frontend && npm install && npm run dev
# → http://localhost:5173 (proxies /api to :8000)
```

## What you get

- **Single game & parallel arena (1–36 boards)** — live canvases, per-tick teacher-move
  probability bars, tick-by-tick replay.
- **Showdown** — pure model / assisted (mask) / assisted+abstention / teacher / random
  policies compared on fixed seed suites, with mask interventions and fallbacks
  counted separately from raw model skill.
- **Honest evaluation** — move-level accuracy vs teacher labels on held-out episodes,
  majority/random baselines always shown, full tick-path latency p50/p95/p99,
  calibration reports against the teacher-label target.

## Architecture (summary)

```
Define Game Rules Contract → Generate Example Games (offline) →
Build Labeled Context (state → teacher move) →
Start Session (1..36 parallel boards) →
Tick Loop: Encode States → Async Batched Inference (KV-cached) → Apply Policy →
Live Dashboard (36-board grid) → Episode Metrics → Leaderboard & Export
```

See the design document for the full component design, evaluation plan, and the
hypotheses this app exists to validate.
