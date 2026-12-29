# TabICL-Powered Snake — System One Game Decider

[![CI](https://github.com/JPFuquenPaez/tabsnake/actions/workflows/ci.yml/badge.svg)](https://github.com/JPFuquenPaez/tabsnake/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![Node 20+](https://img.shields.io/badge/node-20%2B-339933)](https://nodejs.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](./LICENSE)

A web application where TabICLv2, an open tabular foundation model, plays Snake — one board
or 36 in parallel — by encoding each board state as one lossy tabular row (35 features) and
returning a typed move decision (up / down / left / right) with class probabilities.

The approach is **supervised imitation of a heuristic teacher**: TabICL imitates an expert
policy (BFS-to-apple + flood-fill survival) from labeled (state, move) examples — entirely
**in-context** (a KV-cached context; no gradient training anywhere in the project). It is
not reinforcement learning and not native planning.

## What this is — and what it is not

- **Is** behavioral cloning via in-context learning: the "training set" is a labeled context, fitting means caching it, scaling means adding rows.
- **Is not** reinforcement learning, and not search/planning at inference time (the teacher uses search — offline, while generating labels).
- Probabilities estimate the **teacher's action label** — never survival or apple-eating odds. An "80% up" means: on similar states, the teacher chose *up* ~80% of the time.
- Safety-mask interventions and teacher-fallback abstentions are counted and shown **separately** from raw model skill.

## Measured results

Everything below reproduces with one command — hermetic (it provisions a fresh context into
a scratch dir; `./data` is never touched) and pinned (fixed seeds end to end):

```bash
uv run python scripts/bench_suite.py            # full run
uv run python scripts/bench_suite.py --skip-model   # headless baselines only
```

**Measured on Apple M4 Pro, MPS (Apple GPU / Metal), torch 2.14.1, tabicl 2.2.0.**
Suite: fixed seed 7 — 36 boards, 200-tick cap, 20×20 solid walls. Context: 4,000 rows
(200 teacher episodes, budget 4,000, generation seed 0). Inference: 8 estimators,
temperature 0.9, session seed 42.

| policy | apples — mean [95% CI] | apples — median (IQR) | survival ticks | dead / alive-at-cap |
|---|---|---|---|---|
| random | 0.06 ± 0.08 | 0 (0–0) | 44.2 | 36 / 0 |
| majority (always *up*) | 0.06 ± 0.08 | 0 (0–0) | 11.0 | 36 / 0 |
| **pure TabICL** | 13.19 ± 0.92 | 14 (12–14.2) | 191.3 | **7** / 29 |
| **assisted (safety mask)** | 13.75 ± 0.60 | 14 (13–14.2) | 199.9 | **1** / 35 |
| assisted + abstention | 13.75 ± 0.60 | 14 (13–14.2) | 199.9 | 1 / 35 |
| teacher (upper bound) | 14.00 ± 0.62 | 14 (13–15) | 200.0 | 0 / 36 |

*(No policy won a board within the cap — "won" is 0 across the suite. CIs are across the 36 boards of one suite.)*

- **Pure in-context imitation reaches ≈94% of the teacher's apples** — and 7 of 36 boards die: textbook behavioral-cloning covariate shift, unmitigated.
- **The safety mask fires 6 times across 7,200 board-ticks — deaths drop from 7 to 1**, apples 13.19 → 13.75, now statistically indistinguishable from the teacher. Its measurable cost on this suite: nothing — it only suppresses immediately-fatal moves.
- Abstention (threshold 0.35) fired once — 98% holdout agreement keeps confidence high; the row is identical to assisted here.
- The **majority baseline dies on tick 11 of every board** — the floor these rows must be read against.

**Holdout teacher-agreement** (did the model actually learn the policy?): TabICL argmax agrees
with the true teacher label on **98.0%** of a seeded 4,096-state subsample of the 19,000
held-out states; the holdout's own majority label ('down') gets **25.9%**. (3.7 s of prediction.)

**Tick latency — 36 boards @ 8 tps target** (74 ticks, batch size 36): p50 **131.4 ms** ·
p95 **149.1 ms** · p99 **194.0 ms**. Phase p50s: infer **96.2 ms**, encode 34.4 ms, mask /
simulate / serialize < 0.3 ms each. The 125 ms budget (1 s / 8 tps) is missed by ~5%: the
sustained rate is **7.5 tps** on this hardware. Live percentiles are exposed per session in
the UI (Monitoring tab).

First full run costs: ~110 MB checkpoint download (once), ~3.6 min context provisioning
(once per context), 5.7 s KV-cache fit, ~14 min suite, 3.7 s holdout, 10 s latency probe.
The script prints this table and writes a full JSON report (per-board scores, phases, meta).

## Model & Context Card

| | |
|---|---|
| Model | TabICLv2 classifier — [`jingang/TabICL`](https://huggingface.co/jingang/TabICL) (BSD-3-Clause); checkpoint `tabicl-classifier-v2-20260212.ckpt`, ~110 MB, auto-downloaded on first model session |
| Library | `tabicl>=2.2.0` (2.2.0 measured) · torch 2.14.1 |
| Input | exactly **35 features, schema `v1`** — one lossy tabular row per board state |
| Aliasing | distinct states can project to the same row. Different-label duplicates are kept and flagged as **representation aliases** — never silently deduplicated. The measured default context has 0 aliases; every context record ships its alias list and build warnings. |
| Context | 4,000 teacher-labeled rows, class-balanced by budget (1,000 per move), from 200 episodes (100,000 generated examples) |
| Splits | episode-level **70 / 20 / 10** (context / holdout / calibration) — frozen *before* selection, so no state from a holdout episode ever leaks into the context |
| Inference | pure in-context learning: the context is fit once into a KV cache (5.7 s for 4,000 rows); every tick is a batched, lookup-shaped predict over ≤36 rows. 8-estimator ensemble, temperature 0.9. |
| Intended use | a research demo of tabular in-context learning under latency constraints |
| Non-claims | probabilities are teacher-label estimates, not survival odds; no RL; no inference-time planning; not a game-playing product |

## Why TabICL fits this

TabICL is a tabular foundation model built for in-context learning: a two-stage
column-then-row attention pass over the labeled context, then KV-cached, lookup-shaped
prediction per query row (TabICL: Qu et al., ICML 2025; TabICLv2: arXiv 2602.11139 —
[full citations below](#citation)). That maps exactly onto this loop: cache the context
once (seconds), then answer every tick's batch under a latency budget. And every knob a
gradient pipeline would call "training" — context size, class balance, ensemble size
(`n_estimators`), temperature — is a live, per-session choice here: **in-context scaling
replaces gradient descent.**

## Architecture

```
Define Game Rules Contract → Generate Example Games (offline) →
Build Labeled Context (state → teacher move) →
Start Session (1..36 parallel boards) →
Tick Loop: Encode States → Async Batched Inference (KV-cached) → Apply Policy →
Live Dashboard (36-board grid) → Episode Metrics → Leaderboard & reproducible benchmark
```

Full component design, evaluation plan, and hypotheses:
[`System Design  TabICL-Powered Snake — System One Game Decider.md`](./System%20Design%20%20TabICL-Powered%20Snake%20—%20System%20One%20Game%20Decider.md)
— narrated walkthrough in [`DEMO_GUIDE.md`](./DEMO_GUIDE.md).

## Quick start

Requirements: `uv`, Node ≥ 20.

```bash
# Backend deps (+ dev/science groups)
uv sync --group dev --group science

# Provision the default teacher-label context (~3-4 min: episode simulation)
uv run python scripts/provision.py

# Start the API (checkpoints auto-download on first inference, ~110MB)
uv run python -m backend.main

# Frontend (separate shell)
cd frontend && npm install && npm run dev
# → http://localhost:5173 (proxies /api to :8000)

# Reproduce every measured number in this README (hermetic, pinned seeds)
uv run python scripts/bench_suite.py
```

## Configuration

All settings are `SNAKE_`-prefixed environment variables (pydantic-settings):

| Variable | Default | Purpose |
|---|---|---|
| `SNAKE_STORAGE` | `json` | storage backend: `json` (no external services) or `postgres` |
| `SNAKE_DATABASE_URL` | — | Postgres DSN, used when `SNAKE_STORAGE=postgres` |
| `SNAKE_DATA_DIR` | `data` | JSON store + artifacts root (contexts, replays, SHAP, bench reports) |
| `SNAKE_PORT` | `8000` | API port — the Vite dev proxy targets it (use when 8000 is taken) |
| `SNAKE_DEFAULT_BOARDS` | `36` | default boards per session |
| `SNAKE_DEFAULT_TPS` | `8.0` | default ticks per second |
| `SNAKE_MAX_BOARDS` | `36` | session clamp |
| `SNAKE_MIN_TPS` / `SNAKE_MAX_TPS` | `0.5` / `20` | session clamps |
| `SNAKE_INFERENCE_TIMEOUT_S` | `20.0` | per-batch inference timeout in live sessions |
| `SNAKE_CORS_ORIGINS` | `http://localhost:5173,…` | allowed CORS origins (dev: Vite) |

## Testing & CI

```bash
uv run pytest -m "not slow"   # fast suite (110 tests) — the developer loop
uv run pytest -m slow         # model-weight tests (checkpoints; excluded by default)
uv run ruff check .           # lint (repo-wide clean)
cd frontend && npm ci && npm run build   # TypeScript check + build
```

CI ([badge](https://github.com/JPFuquenPaez/tabsnake/actions/workflows/ci.yml)) runs lint,
the fast suite, and the frontend build on every push and pull request.

## Known limitations & research questions

- **Covariate shift / compounding error** — this is behavioral cloning, not DAgger: the model
  imitates teacher-visited states, and its own mistakes take it off-distribution (pure dies
  7/36). The safety mask mitigates; the principled fix — pause on a failure, add the teacher
  label, re-fit the KV cache in seconds, replay the same seed — is designed but not yet built.
- **Lossy schema v1 aliases** — 35 features collapse distinct states onto one row. Aliased
  different-label rows are kept and flagged; the alias list ships on every context record.
- **Deterministic tie-breaking** — probability ties resolve by the estimator's class order;
  the majority baseline's "always up" on a perfectly balanced context is exactly this.
- **Wrap parity unmeasured** — torus boards (`wrap=true`) are fully supported (engine,
  features, invariants, all tested), but the measured suite above is solid-wall 20×20.
- **Latency headroom** — the 8-tps budget is missed by ~5% at 36 boards on MPS, and inference
  dominates ticks (96 of 131 ms p50). CPU and CUDA paths are unmeasured.

## Citation

If you use this software, please cite it (also available as [`CITATION.cff`](./CITATION.cff)):

```bibtex
@software{fuquenpaez2026tabsnake,
  author  = {Fuquen Paez, JP},
  title   = {tabsnake: TabICL-Powered Snake --- a System One Game Decider},
  year    = {2026},
  version = {0.1.0},
  license = {MIT},
  url     = {https://github.com/JPFuquenPaez/tabsnake}
}
```

The model this project demonstrates:

```bibtex
@inproceedings{qu2025tabicl,
  title     = {Tab{ICL}: {A} Tabular Foundation Model for In-Context Learning on Large Data},
  author    = {Qu, Jingang and Holzm{\"u}ller, David and Varoquaux, Ga{\"e}l and Le Morvan, Marine},
  booktitle = {International Conference on Machine Learning},
  year      = {2025}
}

@article{qu2026tabiclv2,
  title   = {{TabICLv2}: {A} better, faster, scalable, and open tabular foundation model},
  author  = {Qu, Jingang and Holzm{\"u}ller, David and Varoquaux, Ga{\"e}l and Le Morvan, Marine},
  journal = {arXiv preprint arXiv:2602.11139},
  year    = {2026}
}
```

## License

MIT — see [`LICENSE`](./LICENSE).
