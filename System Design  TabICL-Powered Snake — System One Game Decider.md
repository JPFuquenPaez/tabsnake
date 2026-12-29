# System Design: TabICL-Powered Snake — A System One Game Decider

A web application where TabICL, an open tabular foundation model, plays Snake — one game or 36 in parallel — by encoding each board state as a row of tabular features and returning a typed move decision (up / down / left / right) with class probabilities. The design is **inspired by** the SAP experiment in which Jev and RPT-1.6 both played 36 Snake games in parallel, where Jev struggled to choose moves across multiple boards simultaneously and the large number of numerical columns quickly exceeded its context window ([SAP Community](https://community.sap.com/t5/technology-blog-posts-by-sap/jev-vs-rpt-the-decision-layer-is-here-and-rpt-already-speaks-its-language/ba-p/14497557)). The SAP post does not specify its board encoding, game rules, example-generation policy, or numerical results — so this design is a **from-scratch architecture informed by that experiment's framing, not a reproduction of it**. Every TabICL-specific advantage below is a **design hypothesis to validate**, not a demonstrated result.

**Framing:** Snake is a System One task — fast, schema-constrained decisions (a move) with no need for written reasoning. The approach is **supervised imitation of a heuristic teacher**: TabICL learns to imitate an expert policy from labeled (state, move) examples. It is not reinforcement learning and not native planning.

---

## 1. Product Scope

### 1.1 What the App Does

```
Define Game Rules Contract → Generate Example Games (offline) →
Build Labeled Context (state → teacher move) →
Start Session (1..36 parallel boards) →
Tick Loop: Encode States → Async Batched Inference (KV-cached) → Apply Policy →
Live Dashboard (36-board grid) → Episode Metrics → Leaderboard & Export
```

### 1.2 The Decision Contract

| Element | Value |
|---------|-------|
| State | The board, encoded as one **lossy** tabular row (see 4.2) |
| Question | "Which move would the teacher make here?" |
| Typed decision | One of `up`, `down`, `left`, `right` |
| Probability semantics | `predict_proba` estimates the **teacher's action label** — it is NOT a probability of survival or of eating the apple |
| Output guarantee | Typed by the application's class mapping and validation layer — the estimator's `classes_` are the four moves and the adapter selects among them; it is not an unconditional model guarantee |

### 1.3 Design Hypotheses (To Validate — Not Demonstrated Results)

| Hypothesis | Rationale | Validation |
|------------|-----------|------------|
| Parallel boards batch well: 36 states in one `predict()` call against a shared context | ICL means one fixed context serves many test rows; KV caching supports reuse — but it does **not** by itself establish that a tick is cheap enough | Measure full tick-path latency (encode → infer → mask → simulate → serialize) under 36 boards at the target tick rate |
| The ~25–35 numerical-feature schema fits TabICL's reported pre-training range (2–100 features) | Avoids Jev's reported context-overflow failure mode; the range is TabICL's **reported pretraining range**, not a proven Snake operating range | A/B evaluation: basic features vs BFS/flood-fill-enriched features; check the representation actually distinguishes the teacher's choices |
| Batch composition does not affect decisions | Assumes per-row independence in batched `predict()` | Verify empirically: evaluate the same board alone vs in a 36-row batch, and under row reordering, against the pinned implementation |
| KV-cached warm serving keeps tick cost low | The README documents cache reuse for repeated inference on the same training data | Measure p50/p95/p99 per tick; count SLO violations |

### 1.4 Modes

| Mode | Description |
|------|-------------|
| **Single game** | One board, live move probabilities per tick |
| **Parallel arena** | 36 boards in one session (matching the SAP experiment's scale), batched inference per tick |
| **Showdown** | Policies side by side: random baseline, expert teacher, TabICL (pure / masked / masked+abstention) |
| **Replay & inspect** | Tick-by-tick replay: state features, probabilities, chosen move, mask interventions, outcome |

---

## 2. Game Rules Contract

All components — labels, danger features, masks, evaluation — derive from this single contract. The expert policy and the safety mask compute hypothetical transitions with the **same function the engine uses**, so they can never disagree with the simulator.

| Rule | Specification |
|------|---------------|
| Board | Configurable grid (default 20×20); **solid walls** by default; wrapped boundaries optional |
| Obstacles | None by default; optional fixed obstacle set defined per session config |
| Initial snake | Fixed starting position and direction, defined per config (deterministic given seed) |
| Direction reversal | **Illegal** — the engine ignores a move that reverses the current direction (the mask treats it as unavailable, matching the engine) |
| Tail-cell moving | A move into the cell the tail currently occupies is **legal if and only if** the tail vacates on that step (i.e., the snake does not grow this tick). The transition function encodes this exactly |
| Growth & food | Eating an apple grows the snake by one segment; food spawns uniformly on **empty cells** |
| Terminal states | `DEAD` (collision with wall / obstacle / own body), `WON` (board filled), or `STEP_LIMIT` (configurable episode step limit) |
| Seeding | Per-board seeds derived from the session seed; food placement fully reproducible |

**Illegal-action masking vs collision-avoidance assistance (explicitly distinguished):**

| Concept | Definition | Status |
|---------|-----------|--------|
| Illegal-action masking | Hide moves the engine would ignore (direction reversal) | Fair — equivalent to any game interface |
| Collision-avoidance assistance | Zero out moves that are legal but fatal this tick | **Extra assistance beyond what an ordinary Snake interface gives a human** — an explicit policy choice, measured separately, never presented as raw model skill |

---

## 3. High-Level Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline: Context Preparation"]
        SIM[Headless Game Simulator<br/>rules contract]
        TEACHER[Expert Teacher Policy<br/>BFS-to-apple + survival]
        ENCODE[State Encoder<br/>schema v1]
        RELABEL[Teacher Relabeling<br/>of model-visited states]
        CTX[Context Builder<br/>filter + balance + budget]
    end

    subgraph Runtime["Runtime: Tick Path"]
        ORCH[Session Orchestrator<br/>async, one outstanding batch per session]
        ENGINE[Vectorized Game Engine<br/>1..36 boards, rules contract]
        ENC2[State Encoder<br/>same schema as context]
        WORKER[Inference Worker<br/>async process pool<br/>pinned checkpoint + KV cache]
        POLICY[Policy Layer<br/>illegal-mask / assist-mask / abstain]
    end

    subgraph Client["Client"]
        UI[Live Dashboard<br/>WebSocket, coalesced frames]
    end

    subgraph Storage["Storage"]
        META[(PostgreSQL<br/>sessions, decisions, metrics)]
        STORE[(Object Storage<br/>contexts, replays)]
    end

    SIM --> TEACHER
    TEACHER --> ENCODE --> CTX
    SIM --> RELABEL --> CTX
    CTX --> WORKER
    ORCH --> ENGINE
    ENGINE -->|states| ENC2 -->|batch + metadata| WORKER
    WORKER -->|probabilities| POLICY
    POLICY -->|moves| ENGINE
    ENGINE -->|frames| UI
    ORCH --> META
```

**Tick path (measured end-to-end, not inference alone):** engine states → encode → async inference worker → policy layer (masks / abstention) → moves applied to the **matching state snapshot** → simulate → serialize frames to the dashboard.

---

## 4. Component Design

### 4.1 Game Engine (Vectorized, Headless)

A deterministic, seeded simulator implementing the rules contract. The authoritative simulation runs server-side; the frontend is a pure renderer.

| Aspect | Design |
|--------|--------|
| Boards per session | 1–36 (SAP experiment scale) |
| Tick rate | Configurable; the tick budget defines the **end-to-end** latency requirement (encoding + inference + masking + simulation + serialization) |
| Determinism | Seeded RNG; every episode replayable by re-applying recorded moves |
| Batch masking | Dead/finished boards are excluded from the tick's inference batch |
| API | `step(moves, snapshot_id)`, `states()`, `alive_mask`, `events` |

### 4.2 State Encoder (Board → One Lossy Tabular Row)

The encoder produces a **lossy summary** of the board, not a complete representation: different body arrangements can produce identical feature rows while requiring different moves. This limitation is documented and evaluated (see 4.8): the A/B feature-set comparison checks whether the schema distinguishes the teacher's choices. Where it cannot, richer features or a larger context are the levers.

| Feature group | Columns | Notes |
|---------------|---------|-------|
| Head & direction | `head_x`, `head_y`, `dir_x`, `dir_y` | Normalized to grid size |
| Apple (relative) | `apple_dx`, `apple_dy`, `apple_ahead`, `apple_left`, `apple_right` | Relative encoding is size-independent |
| Immediate danger | `danger_ahead`, `danger_left`, `danger_right` | Computed with the **engine's own transition function** (includes tail-vacates rule) |
| Wall distances | 4 columns | |
| Body awareness | `body_length`, `tail_x`, `tail_y` | |
| Local occupancy | 8-direction occupancy (or 3×3 local window) | |
| Mobility | `flood_ahead`, `flood_left`, `flood_right` | Reachable free space per hypothetical move — computed with the engine's transition function |
| Path signal | `path_to_apple_exists`, `path_len` | BFS result |
| Session dynamics | `steps_since_apple`, `apples_eaten` | |

**~25–35 numerical columns** — within TabICL's **reported** 2–100 feature pre-training range (a hypothesis to validate, not a guarantee of fit). Note that the BFS and flood-fill features already perform substantial planning **outside** TabICL — the model imitates the teacher over these enriched inputs rather than planning natively.

**Design rules:** features come from the board alone (no future leakage is possible — the encoder cannot see upcoming food or RNG state); relative encodings generalize across positions; the schema is **versioned** and a context built for schema v1 is rejected against schema v2, never imputed.

### 4.3 Example Generation (Offline)

TabICL requires labeled examples: `(state, teacher_move)` pairs. The framing is **supervised imitation of a heuristic teacher** — not RL, not native planning.

**1. Teacher policy (primary source).** BFS to the apple with a survival check (flood-fill). Its moves are labels:

```python
# Illustrative pseudocode — full implementation in the teacher module.
# All hypothetical transitions use the ENGINE's transition function.
def teacher_move(board):
    # 1. Engine-legal actions FIRST (reversal is ignored by the engine —
    #    a hypothetical transition through a reversal can look safe while
    #    the labeled action is actually unavailable).
    legal = engine_legal_moves(board)
    # 2. Then collision safety among legal moves
    safe = [m for m in legal if not engine_collision_next(board, m)]
    if not safe:
        return legal[0]  # unavoidable death this tick; label a legal action
    max_space = max(flood_fill(board, m) for m in safe)
    spacious = [m for m in safe if flood_fill(board, m) >= 0.9 * max_space]
    path = bfs_to_apple(board)
    if path and path[0] in spacious:
        return path[0]
    return spacious[0]
```

**2. Model-visited states, teacher-relabeled.** For model trajectories, an apple later in the episode does not prove every preceding action was good. The correct procedure: collect states the **model** visits, then ask the teacher to relabel them. This preserves difficult recovery states (which wholesale exclusion of losing episodes would discard) while keeping labels teacher-grounded.

**3. Human demonstration (optional).** A playable mode records human moves as examples.

**Quality rules:**
- Class balance across the four moves is enforced with a **total budget across the four available classes** (see 4.4)
- Examples drawn from diverse episodes (seeds, board sizes, game phases)
- **Deduplication happens within the context partition only, after episode-level partitions are frozen** (see 4.8). Identical feature rows with *different* teacher labels are NOT arbitrarily deduplicated — they are flagged as **representation aliases** (the lossy schema maps distinct states to one row) and kept, because they expose the representation's limitation rather than noise to be cleaned

### 4.4 Context Builder

The context is the labeled example set — by the ICL contract, the examples are the model. The builder allocates a **total row budget across the four classes**, with per-class caps and explicit redistribution of shortages:

```python
# Illustrative pseudocode — full implementation in the context service.
class ContextBuilder:
    """Assembles the labeled (state, move) context for TabICL.

    Budget arithmetic (4 classes):
    - total_budget is allocated ACROSS the four classes, with each class
      capped at max_class_share (default 40%) so no move dominates.
    - If a class has fewer available examples than its share, the surplus
      is redistributed to the other classes (bounded by their caps and
      availability).
    - The result always contains a valid mapping for ALL FOUR moves
      (a class with zero examples aborts the build — the model could
      never predict that move).
    """

    def build(self, examples, *, total_budget=5000, max_class_share=0.4):
        return self._budgeted_across_classes(examples, total_budget,
                                            n_classes=4,
                                            max_class_share=max_class_share)
```

Guidance shown in the UI: TabICL's tested range is 300–100K context rows and 2–100 features ([TabICL README](https://github.com/soda-inria/tabicl)); the builder warns on requests outside it. These are guidance values; resource budgets are configurable.

### 4.5 The TabICL Decision Service (Async Inference Worker)

A synchronous `predict_proba()` inside the API event loop would block pause commands, streaming, and other sessions. Inference therefore runs in a **dedicated async worker pool**; the orchestrator never blocks on it.

```python
# Illustrative pseudocode — full implementation in the inference service.
# Checkpoint and package versions are PINNED per session; checkpoints are
# provisioned at deploy time, never downloaded on the request path.
from tabicl import TabICLClassifier

class SnakeInferenceWorker:
    """Warm worker: prepare_context() once per context version, then serve
    batched predict calls against the retained estimator + KV cache."""

    def prepare_context(self, X_context, y_context, cfg=None):
        cfg = cfg or {}
        est = TabICLClassifier(
            n_estimators=cfg.get("n_estimators", 8),
            softmax_temperature=cfg.get("temperature", 0.9),
            kv_cache=True,          # context projections built HERE, off the tick path
            random_state=cfg.get("seed", 42),
            model_path=PINNED_CLASSIFIER_CKPT,
        )
        est.fit(X_context, y_context)
        self.registry.put(self.context_version, est)
        return self.context_version

    def decide_batch(self, batch):
        """One call for ALL live boards in the tick. Labels derived from
        classes_ + argmax of predict_proba (single inference pass, no
        duplicate predict call)."""
        est = self.registry.get(batch["context_version"])
        proba = est.predict_proba(batch["state_rows"])       # [n_boards, 4]
        # Persist the ACTION ORDER from classes_ alongside the probabilities,
        # so downstream masks can never confuse array positions with moves.
        idx = proba.argmax(axis=1)
        return {
            "moves": est.classes_[idx],
            "probabilities": proba,
            "action_order": list(est.classes_),
            "batch_identity": batch["identity"],   # echoed back for validation
        }
```

**Batch metadata and snapshot matching.** Every inference batch carries `session_id`, `episode_id` per row, `board_id` per row, `tick_id`, and `context_version`. Results are applied **only to the matching state snapshot**: after a pause, restart, context change, or board termination, stale predictions are discarded, never applied. A prediction produced for tick *n* is invalid for tick *n+1*.

**Concurrency and backpressure:**

| Rule | Design |
|------|--------|
| Outstanding batches | At most **one** outstanding decision batch per session |
| Queues | Bounded queues; full queue → the orchestrator slows the simulation clock (below) |
| GPU concurrency | Bounded worker pool across sessions |
| Inference timeout | Configurable; on timeout: **assisted modes** fall back to the teacher policy (logged as a fallback event, not silent); **pure-model mode** pauses the session and records an inference failure — a teacher fallback there would be assisted play, not raw TabICL performance |
| Overrun behavior | If the tick path exceeds the budget, **slow the simulation clock** — never skip game transitions and never launch catch-up bursts |
| WebSocket backpressure | Rendering frames may be **coalesced** under client lag; simulation actions are **never dropped** |

**Serving-shape hypothesis (to validate):** all boards share one context, so KV-cache reuse amortizes across ticks — each tick processes only the live state rows. Whether that is cheap enough at the target tick rate is a measurement, not an assumption.

### 4.6 Policy Layer

Three explicit policies, compared in Showdown mode:

| Policy | Behavior | Notes |
|--------|----------|--------|
| **Pure model** | Play the argmax move, even if fatal | Honest measurement of raw imitation skill |
| **Assisted model** (default) | Zero out probabilities of moves that are **illegal** (reversal) and — as explicit **collision-avoidance assistance** — moves that are legal but fatal this tick; renormalize; argmax | Assistance beyond a normal game interface; measured separately |
| **Assisted + abstention** | Additionally fall back to the teacher when the max renormalized probability is below a threshold | Threshold selected on the calibration split **of this exact policy pipeline** — masking and renormalization change the probabilities, so a threshold validated on raw outputs is invalid for masked outputs unless re-evaluated as such |

If all legal moves are fatal, play argmax (death is unavoidable). **Zero-mass branch:** masking can zero out every action the model favors while safe actions still exist (their predicted probabilities may all be zero). The mask must not divide by zero — in that case it uses a documented deterministic fallback (first safe action in a fixed canonical order), records the intervention as a mask-driven decision, and flags the state as out-of-distribution for review. The policy layer is deterministic game logic applied after the model: the model's probabilities inform, the mask decides what is safe.

### 4.7 Game Orchestrator (Async Tick Loop)

```python
# Illustrative pseudocode — full implementation in the orchestrator.
class GameOrchestrator:
    async def run_session(self, n_boards=36, ticks_per_second=8, policy="assisted"):
        engine = GameEngine(n_boards=n_boards, seed=self.seed)
        while engine.any_active() and not self.stop_requested:
            snapshot = engine.capture_snapshot()         # captured BEFORE inference
            states = engine.states(snapshot)              # encode live boards
            if not states:
                break
            batch = self.make_batch(states, snapshot)
            result = await self.worker.decide_batch(batch)   # async, bounded
            # The worker ECHOES the batch identity (session generation,
            # snapshot id, tick id, ordered board ids); validate against
            # the CAPTURED snapshot before applying. Mismatches (restart,
            # pause, context change, board termination in between) are
            # discarded — a stale prediction is never applied.
            if not self.validates(result, snapshot, self.generation):
                continue
            moves = self.policy.apply(result, snapshot, policy=policy)
            frames, events = engine.step(moves, snapshot)   # CAPTURED snapshot
            self.metrics.record_tick(engine, result, moves, events)
            await self.ws.broadcast_coalesced(frames)
            await self.pace(ticks_per_second)            # slows on overrun
```

Session config is stored for reproducibility: initial board/rules configuration, per-board seeds, **applied actions** (the recorded moves actually executed), schema version, package/checkpoint versions, and inference configuration.

### 4.8 Evaluation

**Partitions and hygiene (one consistent rule, in order):**
1. **Freeze episode-level partitions first** — before context selection, filtering, or calibration
2. **Deduplicate within the context partition only**: identical feature-and-label examples collapse to one; identical features with *different* teacher labels are flagged as representation aliases and retained (see 4.3)
3. **Audit cross-partition feature overlap** — report **seen-vs-unseen-state performance** rather than promising disjoint feature states; repeated initial states across episodes may be unavoidable, and test cases are never discarded to make the representation look cleaner
- Fixed held-out seed suites; repeated episodes for policy comparisons (same seeds across policies)
- Report **mask interventions and fallback frequency separately** — hybrid performance is never presented as raw TabICL skill

**Metrics:**

| Level | Metrics |
|-------|---------|
| Move-level | Accuracy vs teacher labels (held-out episodes); per-move precision/recall; majority/random baselines always shown |
| Probability semantics | Reliability diagram against the **teacher-label target** (does a 0.8 "up" probability correspond to the teacher choosing "up" 80% of the time on similar states?) — explicitly NOT a survival/apple probability |
| Episode-level | Apples per episode, survival ticks, win rate, collision breakdown (wall / self), and **step-limit terminations reported separately** from collisions |
| System-level | Full tick-path latency p50/p95/p99 (encode + infer + mask + simulate + serialize), batch size, SLO violations, fallback counts |
| Representation | A/B: basic features vs BFS/flood-fill-enriched features — does the enriched schema distinguish the teacher's choices? |
| Batch consistency | Same board evaluated alone vs in a 36-row batch, and under row reordering — verified empirically against the pinned implementation, not assumed |

### 4.9 Explainability

```python
from tabicl.shap import get_shap_values

shap_values = get_shap_values(
    estimator=est, X_test=sample_states, attribute_names=FEATURE_NAMES,
)
```

Per-tick inspection: SHAP contributions per decision (e.g., `danger_ahead` pushing against "forward"). Artifacts stored per episode in object storage; the replay UI renders waterfalls.

### 4.10 Live Dashboard (Frontend)

**Tech:** React + TypeScript + Canvas + WebSocket.

| Element | Description |
|---------|-------------|
| Board grid | 36 live mini-canvases; finished boards dimmed with final scores |
| Focus view | Full-size board + live move probabilities (4 bars), tick history, SHAP highlights, mask-intervention flags |
| Session stats | Apples/min, boards alive, mean survival, apples leaderboard, fallback/mask-intervention counters |
| Policy panel | Active policy, context version, n_estimators, tick rate |
| Showdown tab | Leaderboards across policies and baselines, same seed suites |
| Controls | Pause, step-through, speed, restart with new seed, board count |

Rendering frames may be coalesced under client lag (WebSocket backpressure); simulation actions never are.

---

## 5. Data Model (PostgreSQL)

```mermaid
erDiagram
    CONTEXT ||--o{ SESSION : used_by
    CONTEXT ||--|{ EXAMPLE : contains
    SESSION ||--|{ EPISODE : runs
    EPISODE ||--o{ TICK_DECISION : records

    CONTEXT {
        uuid id PK
        string schema_version
        string strategy
        int n_examples
        int n_features
        jsonb class_balance
        string storage_uri
        timestamp built_at
    }

    EXAMPLE {
        uuid id PK
        uuid context_id FK
        jsonb state
        string move
        string source
        string episode_seed
    }

    SESSION {
        uuid id PK
        uuid context_id FK
        string policy
        int n_boards
        float ticks_per_second
        string rules_config
        jsonb seeds
        string checkpoint_version
        string schema_version
        jsonb applied_actions
        timestamp started_at
    }

    EPISODE {
        uuid id PK
        uuid session_id FK
        int board_index
        int apples
        int survival_ticks
        string outcome
    }

    TICK_DECISION {
        uuid id PK
        uuid episode_id FK
        int tick
        int board_id
        int snapshot_id
        jsonb raw_probabilities
        jsonb masked_probabilities
        string raw_move
        string applied_move
        bool mask_intervened
        bool fallback_used
        float tick_latency_ms
    }
```

Replay = recorded **applied moves** re-run through the deterministic engine. "Bit-exact replay" means exactly this — it does **not** promise identical decisions from re-running GPU inference (ensemble sampling, batching, and hardware may vary). Replays, SHAP artifacts, and raw context files live in object storage; the DB stores URIs, probabilities, and metrics.

---

## 6. API Surface

```
POST   /api/v1/contexts                    # Build context (examples → artifact)
GET    /api/v1/contexts/{id}               # Size, balance, schema version
POST   /api/v1/sessions                    # Start session (context, policy, boards, seed, rules)
POST   /api/v1/sessions/{id}/control       # pause / resume / step / speed / stop
GET    /api/v1/sessions/{id}               # Live status
WS     /api/v1/sessions/{id}/stream        # Coalesced frames + stats (WebSocket)
GET    /api/v1/sessions/{id}/episodes       # Episode results
GET    /api/v1/episodes/{id}/replay        # Tick-by-tick replay (applied moves)
GET    /api/v1/episodes/{id}/explain       # SHAP artifacts for a tick
GET    /api/v1/leaderboard                 # Showdown comparison (fixed seed suites)
POST   /api/v1/contexts/{id}/calibration   # Reliability report on held-out states
```

---

## 7. Security & Observability

| Aspect | Design |
|--------|--------|
| Auth | JWT/OAuth2 from Phase 1 (sessions and contexts per-tenant) |
| Version integrity | Session pins context version + schema version + checkpoint + rules config; mismatches rejected |
| Determinism audit | Every session stores its seed chain and applied actions; episodes replay exactly via the engine |
| Calibration target | Reliability measured against the **teacher-label target**, per context version; alerts when the curve bends. (The prior formulation — "episode outcomes vs predicted move probabilities" — was incorrect: the probabilities estimate teacher labels, not survival) |
| SLO | Full tick-path latency histogram and violation counts per session; fallback and mask-intervention counters tracked separately from raw skill metrics |
| Cost | GPU-seconds per session logged |

---

## 8. Technology Stack

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| Game engine | Python, vectorized (NumPy), rules contract | Deterministic, server-authoritative, batched boards |
| Teacher policy | BFS + flood-fill survival heuristic | Label source, fallback, and baseline — uses the engine's transition function |
| State encoder | Pure Python feature extractor | Stateless, leak-proof, versioned schema |
| Inference | `tabicl` `TabICLClassifier`, KV cache, async worker pool | One context, many test rows per tick — a hypothesis validated by measurement |
| Frontend | React + TypeScript + Canvas + WebSocket | 36-board live grid, coalesced frames |
| API | FastAPI (async) | Non-blocking tick loop + WebSocket streaming |
| Storage | PostgreSQL + S3/MinIO | Sessions, decisions, replay artifacts |
| Monitoring | Prometheus + Grafana | Tick-path latency, SLO violations, calibration, fallbacks |

---

## 9. MVP Roadmap

### Phase 1 — Core Loop (3-4 weeks)

- Rules contract + headless vectorized engine (1–36 boards, seeded, deterministic)
- State encoder (schema v1) and teacher policy (BFS + flood-fill, using the engine's transition function)
- Context builder with 4-class budget allocation and duplicate detection
- TabICL warm decision service (pinned checkpoint, KV cache, async worker, snapshot matching)
- Single-game live dashboard with move probabilities
- Random + teacher baselines; move-level accuracy on held-out episodes

### Phase 2 — Parallel Arena & Policies (3-4 weeks)

- 36-board grid dashboard (SAP experiment scale)
- Policy layer: pure / assisted / assisted+abstention, with mask interventions and fallbacks counted separately
- Showdown leaderboard on fixed seed suites
- Full tick-path latency measurement under 36 boards; overrun → clock-slowdown behavior
- Batch-consistency verification (alone vs batched, row order)

### Phase 3 — Depth (4-6 weeks)

- Model-visited-state collection with teacher relabeling; context versioning
- SHAP per-decision explainability in the replay UI
- Calibration report per context version (teacher-label target)
- A/B feature-set evaluation (basic vs enriched)
- Human-demonstration recording mode
- Fine-tuning path (`FinetunedTabICLClassifier`) if a fixed context underperforms

### Phase 4 — Generalization (ongoing)

- Larger local windows / learned feature selection (training-partition probes only)
- Mid-session context refresh with teacher-relabeled recent states (measured, not assumed to help)
- Other grid games via the same encoder pattern
- Replay rendering in the browser; inference remains server-side (no verified browser runtime for TabICL)

---

## 10. Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Snake as classification | 4 move classes via `TabICLClassifier` | Typed decision; batched parallel boards are batched classification |
| Imitation framing | Supervised imitation of a heuristic teacher | Honest semantics; probabilities estimate teacher labels, not survival |
| Lossy feature schema, documented | ~25–35 numerical columns; A/B evaluation of representation quality | Within the reported 2–100 feature range (hypothesis); limitation documented, not hidden |
| Teacher labels via relabeling | Model-visited states relabeled by the teacher | Preserves difficult recovery states; avoids outcome-label noise |
| One context, batched ticks | KV-cached warm worker, async, snapshot-matched | Amortizes the context; stale predictions never applied |
| Clock slowdown on overrun | Never skip transitions or burst catch-up | Determinism and observability over raw speed |
| Assisted policy measured separately | Mask interventions and fallbacks counted independently | Hybrid performance never reported as raw model skill |
| Server-side inference | Warm workers, measured full tick-path latency | No verified browser runtime; latency targets are validation results |
| Replay semantics | Recorded applied moves through the deterministic engine | "Bit-exact replay" of the game, not of GPU inference |

---

## 11. Referenced Systems & Sources

| Reference | URL | Relevance |
|-----------|-----|-----------|
| SAP: Jev vs. RPT (Snake experiment) | [community.sap.com](https://community.sap.com/t5/technology-blog-posts-by-sap/jev-vs-rpt-the-decision-layer-is-here-and-rpt-already-speaks-its-language/ba-p/14497557) | The 36-parallel-boards Snake experiment and its framing; encoding, rules, and results not specified there — this design is inspired by, not a reproduction of, that experiment |
| TabICL repository (official implementation) | [github.com/soda-inria/tabicl](https://github.com/soda-inria/tabicl) | API surface, checkpoints, KV caching, reported operating ranges |
| TabICL paper (ICML 2025) | [arxiv.org/abs/2502.05564](https://arxiv.org/abs/2502.05564) | ICL architecture, O(n²+nm²) complexity |
| TabICLv2 paper (ICML 2026) | [arxiv.org/abs/2602.11139](https://arxiv.org/abs/2602.11139) | Classification improvements |
| t0.run Forecast Field | [t0.run](https://www.t0.run/) | Design inspiration for the live 36-board grid dashboard |
| Prior system designs | shared assets: "System Design: Predict, Classify & Forecast Platform", "System Design: TabICL-Powered Predict, Classify & Forecast Platform" | Companion documents |
