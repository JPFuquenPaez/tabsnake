# TabICL Snake — Demo Guide & Pitch

*How a tabular foundation model learns to play Snake from examples alone — no training, no neural-network code, no GPU cluster. This guide is written for a general audience: every technical claim is footed in the actual code of this app, cited so a technical reviewer can verify.*

---

## 1. The one-sentence story

> **We hand a foundation model 600 rows of a spreadsheet, and it plays Snake.**

Not 600 rows per board. Not a checkpoint from a long training run. Six hundred examples of "here is the board, here is the move an expert chose" — and a general-purpose tabular model, **TabICL**, figures out the pattern *at inference time* and starts making decisions, live, with confidence scores.

---

## 2. Why this is different from the usual way

### The usual way: train a model for Snake

To make a conventional model play Snake, you would:

1. **Design a neural network** for grids — typically a convolutional net, sometimes with recurrence to remember the growing body.
2. **Collect millions of game frames** (or set up reinforcement learning with a reward function to tune).
3. **Train** — hours to weeks of GPU time, hyperparameter search, debugging loss curves.
4. **Redeploy and retrain** whenever the game changes size, speed, or rules.

Every one of those steps is bespoke engineering for *this one game*.

### This demo: a foundation model reads a table

A **tabular foundation model** is to spreadsheets what an LLM is to text. It was pre-trained, once, by its authors on thousands of public tabular datasets — never seeing Snake. At inference, you show it a *context*: a small table of labeled examples, and it infers the pattern from those examples *on the spot*, the way you'd understand a new card game by watching a few rounds.

**What we did for this demo, end to end:**

1. Simulated 40 games where a hand-coded expert (a pathfinding heuristic, our "teacher") plays Snake.
2. At interesting moments, wrote down **one row per board state** — 35 numbers: where the head is, which adjacent moves are fatal, how much free space each move leads to, which direction the apple is, how long the snake is... (see §4).
3. Labeled each row with the move the expert chose.
4. Stacked ~600 of those rows into a table — the **context**.
5. Handed the table to TabICL and asked: "new row, same columns — which move?"

There is **no training step**. No optimizer, no loss function, no epochs, no checkpoint. The 600-row table *is* the configuration.

**The comparison in one line:** the conventional pipeline's hard part (model architecture + training) is replaced by *a data pipeline you can read in a spreadsheet*. The expensive part moved from weeks of GPU training to something that takes one minute on a laptop CPU.

### Why "foundation model" matters here

A foundation model's core promise is **zero-task-training transfer**: learn general patterns from pre-training, apply them to a task it has never seen, from a handful of examples. This demo is that promise, made visible:

- The model never saw Snake in pre-training — Snake isn't a tabular dataset.
- It gets **600 examples** (less than 0.01% of what a from-scratch CNN Snake agent would need to even move coherently).
- It still plays — not perfectly (§9 is honest about that), but competently enough to eat apples and survive hundreds of ticks, *and it calibrates*: when it says "80% sure the expert would go right," the expert does go right about 80% of the time.

---

## 3. The demo script (5 minutes, live)

**Setup (done before the pitch, ~1 min):**
- Backend: `SNAKE_DEVICE=cpu .venv/bin/python -m backend.main` (the `SNAKE_DEVICE=cpu` matters on the demo laptop — CPU is both faster and immune to Metal/GPU driver issues for this context size)
- Frontend: `cd frontend && npm run dev` → open **http://localhost:5173**

### Beat 1 — The hook (30 seconds)

Open the **Arena** tab with a live session running. Four boards, snakes moving.

> "Everything you see here — every move these snakes make — is decided by a foundation model that has never been trained to play Snake. It learned this game in the last ninety seconds, from a spreadsheet. Let me show you the spreadsheet."

### Beat 2 — The spreadsheet is real (1 minute)

Switch to the **Contexts** tab, click the 600-row context.

> "Each row of this context is one frozen moment of a game. Thirty-five numbers describe that moment: where's the head, is moving left fatal right now, how much room is over there, where's the apple. And one label: the move our expert teacher chose. That's it. We simulate 40 expert games, sample 600 moments, balance the four moves evenly, and stop."

(If asked: the code that builds it is `backend/snake/context.py`; the 35 features are `backend/snake/encoder.py`, listed in §4.)

### Beat 3 — Live decisions with confidences (1.5 minutes)

Back to **Arena**, focus on one board. Point at the four probability bars.

> "Every tick, TabICL reads the board as one new row and outputs a probability for each move — not just 'go right,' but '99.99% go right.' And these are honest probabilities: we measured them. When the model says 80%, the teacher picks that move 80% of the time — that's the calibration report in the Contexts tab. Probabilities mean *agreement with the expert*, not survival odds — we label that in the UI on purpose."

Point out the small badges on the grid cells:

> "The orange `mask` badge is the safety layer: when the model's top choice would crash into a wall, we don't kill the snake for a clean demo — we zero that move's probability and renormalize. We count those interventions openly, and the leaderboard shows them separately, because the interesting claim is *how well the model alone understands the board*, not how well our guardrails hide its mistakes."

### Beat 4 — The pitch: why this generalizes (1 minute)

> "Now the important part. To swap this demo to a different game — chess tactics, HVAC control, a business KPI — we change **one file**: the encoder that writes the 35 numbers. The model, the serving stack, the streaming UI, the calibration reports — none of it is Snake-specific. A CNN Snake agent is a Snake artifact. TabICL with a new context is a **generic decision engine** you configure with a table.
>
> And the context is cheap to rebuild: it's 600 rows sampled from 40 games, rebuilt in about a minute on this laptop. If the game's rules change tomorrow, we regenerate the table — no retraining queue, no GPU budget, no MLOps pipeline."

### Beat 5 — Close the loop with numbers (30 seconds)

**Showdown** tab → Run (use small values: 2–4 boards, ≤100 ticks).

> "Same boards, same seeds, four players: the raw model, the model plus safety mask, the expert teacher, and a random baseline. The teacher is still better — it searches paths exhaustively. But the gap between random and the *raw model* is entirely in-context learning: no gradient was ever taken on Snake data."

---

## 4. What's actually in the 35 numbers (for the technically curious)

The encoder (`backend/snake/encoder.py`) writes one row per board state. A quick tour, grouped:

| Group | Features | What it tells the model |
|---|---|---|
| Where am I? | `head_x`, `head_y`, `dir_x`, `dir_y`, `tail_x`, `tail_y` | Head/tail position and heading, all normalized 0–1 |
| Where's the goal? | `apple_dx`, `apple_dy`, `apple_ahead/left/right` | Apple direction relative to the snake's own heading |
| Is a move fatal *right now*? | `danger_ahead`, `danger_left`, `danger_right` | 1.0 if that move ends the game this tick (uses the engine's exact collision rule, tail-vacates honored) |
| How much room? | `flood_ahead/left/right`, `occ_count_3x3` + 8 neighbor flags | Free space reachable per candidate move; local crowding |
| How are walls shaped? | `wall_up/down/left/right` | Distance to each wall |
| Game state | `path_to_apple_exists`, `path_len`, `steps_since_apple`, `apples_eaten`, `body_length` | Is the apple reachable at all, how far, recent success, size |

Why these 35? They're the minimal *language* in which Snake decisions are explainable — relative danger, relative food, relative space — rather than raw pixels. This is the same instinct as good feature design for any tabular problem: give the model the relationships, not the rendering. And it's a **lossy encoding by design**: the model must generalize over a compressed description, which is exactly what makes the in-context learning non-trivial.

---

## 5. Rigor: what we claim and what we don't

A pitch is only as good as its honesty. Three claims we make, checked:

**1. "No training."** True, with a precise meaning: no optimizer touches model weights *for this task*. The model's pre-training (done once, by TabICL's authors, on public tabular datasets) is what a foundation model *is* — the same sense in which GPT was "not trained" on your prompt. At demo time, the cost of adapting to Snake is **one fit call over 600 rows: ~1.3 seconds on a laptop CPU** (this session's measured number), not a training run.

**2. "It plays from 600 examples."** True. The demo context is 600 rows / 40 episodes, classes balanced 150 per move. The original research-scale context (4,000 rows) exists in the app for comparison — the demo uses the small one to keep memory light and fit-in-seconds; quality degrades gracefully (§8), which is itself a foundation-model talking point: you can trade context size for skill.

**3. "The probabilities are calibrated."** Measured, in-app: **Contexts → calibrate** runs the held-out calibration split (1,500 states) and reports accuracy-per-confidence-bucket. A caveat we say out loud in demos: the target is *teacher-label agreement* — P(model says "up") ≈ P(teacher would say "up") — **not** "probability of surviving." We never claim the model estimates survival; the UI labels this on the probability panel.

**What we do NOT claim:**
- We don't claim the model *beats* the teacher. It imitates it, imperfectly. The leaderboard shows the teacher winning — expected, since the teacher is an exhaustive pathfinder. The demo's claim is about **how little work** it takes to get a competent, calibrated player, not SOTA play.
- We don't claim RL/CNN agents can't be better. They can — at vastly more engineering and compute. This demo is about the *cost-to-competence* curve.
- We don't claim generality beyond tabular state descriptions. Snake conveniently compresses to a table; a raw-pixels game would need a different front-end (that's an encoder problem, not a model problem).

---

## 6. The architecture, one breath (for engineers in the room)

```
Game engine (deterministic, server-authoritative)
   └─ each tick, live boards → 35-feature rows (encoder)
        └─ one batched predict_proba over all live boards (TabICL, KV-cached context)
             └─ policy layer: raw argmax | safety-mask renorm | abstention→teacher
                  └─ moves applied to the SAME snapshot that produced the rows
                       └─ WebSocket → React/canvas grid (pure renderer)
```

Engineering details worth mentioning only if asked: batch identity echo (a stale inference result is never applied to a newer board state — the app validates snapshot identity every tick), coalesced WebSocket frames (dropped *rendering* frames never lose simulation state), per-phase latency histograms (encode/infer/mask/simulate/serialize, p50/p95/p99), and the calibration pipeline over a held-out split.

---

## 7. FAQ (anticipate these)

**"Is this just a lookup table / nearest-neighbor?"**
No. The rows the model sees at decision time are *new* states, and the teacher's labels at similar training states were never identical. The model generalizes: it must map "danger left, apple right, flood right big" to "right" without ever seeing that exact row. That's why the demo shows *live* boards rather than replaying training data. (The rigorous version: move-level accuracy on held-out states is measured by the calibration report — a lookup table would not transfer.)

**"Why not just use the teacher directly, it's better?"**
Because the teacher is bespoke Snake code: BFS + flood-fill over a grid. The whole point is we **don't write a solver per task**. Where the teacher took a day of careful game-specific engineering, the model took a data pipeline. And the teacher is *in the demo* as the baseline precisely to keep us honest.

**"Where's the training data from?"**
We generated it ourselves: 40 games of the teacher playing, sampled to 600 rows. The demo doesn't depend on any external data collection — that's why it can be rebuilt live on stage.

**"What happens if the model picks a fatal move?"**
Depends on the policy you launch: `pure` applies it (the snake dies — a useful demo moment, run it on purpose); `assisted` masks fatal moves (badges count the interventions); `assisted+abstention` additionally defers to the teacher when the model's confidence is below threshold. The leaderboard reports mask interventions and fallbacks **separately** from raw skill, so you can see model skill and safety-net usage apart.

**"How would this scale to more boards?"**
Linearly in the batch: all live boards are encoded into one matrix and one `predict_proba` call per tick — 36 boards is one 36-row batch, the exact serving pattern the design was built around. (On the demo laptop we use CPU + small context; on GPU with a bigger context, 36 boards is comfortably real-time.)

**"Can it play other games?"**
That's the roadmap item, and the honest answer: any process whose state you can write down as a row. Chess endgames, traffic-light phases, inventory reordering — the *encoder* is the per-task work, and it's the same skill as designing good spreadsheet columns. The model, the API, the streaming dashboard, the calibration reports: shared infrastructure.

---

## 8. Honest limits & talking points about them

- **The model imitates, it doesn't plan.** It has no lookahead — its "knowledge" of traps is whatever the teacher's choices implied in similar states. On rare self-trap states it will walk into a dead end the teacher would have avoided. Say this plainly; the mask and abstention policies exist *because* of it, and their counters are shown.
- **Context size is a quality knob, not a bug.** 600 rows → competent; 4,000 rows → sharper (compare the two contexts' calibration reports live). For the pitch: "you tune skill with data volume, at seconds-per-fit, not GPU-weeks-per-retrain."
- **The encoder is human-designed.** We chose the 35 features. A foundation model removes the *training* work, not the *representation* work. The honest framing: TabICL collapses the ML pipeline to schema design + data collection, which is exactly the work domain experts already know how to do — that's the accessibility argument, and it's the strongest one.

## 9. What a first-time audience should walk away with

One sentence, in their words:

> "A general model, pre-trained on nothing related to this game, started playing it credibly from a table of 600 examples — in seconds, on a laptop, with confidence scores I can verify."

Everything else in the demo — the masks, the teacher baseline, the calibration curve — exists to make that sentence *checkable* rather than magical. The dashboard is the evidence; this document is the cross-examination.

---

## Appendix: quick reference for the presenter

- **URLs:** app at `http://localhost:5173`, API docs at `http://127.0.0.1:8000/docs`
- **The demo context id:** `5cd210ce` (600 rows) — launcher auto-picks the smallest context; the 4,000-row context `9011cb81` is the comparison.
- **One-click start:** Arena → "▶ Start demo — 4 boards, assisted" (~90 s first fit on CPU, then ~8 ticks/s at ~42 ms/tick)
- **Showdown:** keep it small (2–4 boards, ≤100 ticks) — it simulates every policy synchronously.
- **If the demo laptop has been awake for days:** reboot before the pitch if possible; macOS's Metal shader-compiler service degrades after long uptime and can abort GPU processes (this project runs on CPU precisely to dodge that).
- **Dangerous-but-fun moment:** launch a `pure` session alongside the assisted one and let the audience watch the unmasked model die once or twice — then point at the mask badge counts on the assisted boards. Turn the failure into the calibration story.
