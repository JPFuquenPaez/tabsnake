// Arena tab (design §4.10): board grid (1–36), focus view with probability
// bars + decision flags + tick history, session controls, live stats.

/** Group feature names for readable display. */
const FEATURE_GROUPS: { title: string; feats: string[] }[] = [
  { title: "where the snake is", feats: ["head_x", "head_y", "dir_x", "dir_y", "tail_x", "tail_y", "body_length"] },
  { title: "where the apple is", feats: ["apple_dx", "apple_dy", "apple_ahead", "apple_left", "apple_right"] },
  { title: "which moves are fatal right now", feats: ["danger_ahead", "danger_left", "danger_right"] },
  { title: "how much room each move leads to", feats: ["flood_ahead", "flood_left", "flood_right", "occ_count_3x3"] },
  { title: "walls & crowding", feats: ["wall_up", "wall_down", "wall_left", "wall_right"] },
  { title: "path to the apple & progress", feats: ["path_to_apple_exists", "path_len", "steps_since_apple", "apples_eaten"] },
];

/** The exact 35-feature row the model read for the focused board this tick. */
function RowTheModelRead({ decision }: { decision: BoardDecision }) {
  const feats = decision.features;
  if (!feats) return null;
  const active = decision.raw_probabilities;
  return (
    <div className="row-read">
      <h4 title="the tabular row the model read this tick">The row the model read this tick</h4>
      <div className="sample-features">
        {FEATURE_GROUPS.map((g) => {
          const vals = g.feats.map((f) => feats[f]).filter((v) => v !== undefined);
          if (!vals.length) return null;
          return (
            <span key={g.title} className="feat-group" title={g.feats.join(", ")}>
              <span className="feat-group-name">{g.title}:</span>{" "}
              {g.feats.map((f) => (
                <span
                  key={f}
                  className={`feat-chip ${feats[f] ? "on" : ""}`}
                  title={`${f} = ${feats[f]?.toFixed(3)}`}
                >
                  {feats[f]?.toFixed(2)}
                </span>
              ))}
            </span>
          );
        })}
      </div>
      <div className="muted small row-read-note">
        35 numbers in, 4 out: up {((active.up ?? 0) * 100).toFixed(0)}% · down{" "}
        {((active.down ?? 0) * 100).toFixed(0)}% · left {((active.left ?? 0) * 100).toFixed(0)}% ·
        right {((active.right ?? 0) * 100).toFixed(0)}%
      </div>
    </div>
  );
}

/** Collapsible story + real data sample + inference flow for first-time viewers. */
export function HowItWorks({ contextId }: { contextId?: string }) {
  const [open, setOpen] = useState(true);
  const [sample, setSample] = useState<import("./api").ContextSample | null>(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    if (!open || !contextId || sample || err) return;
    let cancelled = false;
    contextSample(contextId, 3)
      .then((s) => !cancelled && setSample(s))
      .catch((e) => !cancelled && setErr(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [open, contextId, sample, err]);

  const flow = [
    { n: 1, what: "board state", detail: "the engine freezes the game for a moment" },
    { n: 2, what: "→ 35 numbers", detail: "encoder writes one row: danger flags, free space, apple direction…" },
    { n: 3, what: "→ TabICL reads row + context", detail: "the 600 example rows stay in memory (KV-cached)" },
    { n: 4, what: "→ 4 probabilities", detail: "P(up/down/left/right) — agreement with the expert" },
    { n: 5, what: "→ move applied", detail: "highest-probability legal move; fatal ones masked (counted)" },
    { n: 6, what: "→ repeat ~8×/s", detail: "next tick, next row — batched across all boards" },
  ];

  return (
    <div className="card howitworks">
      <button className="link-toggle" onClick={() => setOpen((v) => !v)}>
        {open ? "▾ What am I looking at? (hide)" : "▸ What am I looking at?"}
      </button>
      {open && (
        <div className="howitworks-body">
          <p>
            <b>A foundation model is playing Snake — without ever being trained to play Snake.</b>{" "}
            Every tick, each board is written as <b>one row of 35 numbers</b> (head position,
            fatal-move flags, free space per direction, apple direction…). TabICL — a{" "}
            <i>tabular</i> foundation model, pre-trained on generic tabular datasets, never on
            games — reads that row and outputs a probability for each move.
          </p>
          <p>
            Its entire knowledge of Snake comes from a few hundred <b>example rows</b> in its
            context: states of expert-played games with the expert's move as the label. No
            training step, no GPU run — adapting to Snake took one table and ~1 second on a
            laptop CPU.
          </p>

          <h4>The inference flow — every tick, every board</h4>
          <ol className="flow-list">
            {flow.map((f) => (
              <li key={f.n}>
                <b>{f.what}</b> <span className="muted">— {f.detail}</span>
              </li>
            ))}
          </ol>

          {contextId && (sample || err) && (
            <>
              <h4>
                Real rows from this session's context{" "}
                <span className="muted small">
                  {sample ? `(the model's examples — ${sample.n_examples} total, 3 shown)` : ""}
                </span>
              </h4>
              {err && <div className="error small">{err}</div>}
              {sample && (
                <div className="sample-rows">
                  {sample.rows.map((r, i) => (
                    <div key={i} className="sample-row">
                      <div className="sample-row-label">
                        expert chose: <b className={`label-${r.label}`}>{r.label}</b>
                      </div>
                      <div className="sample-features">
                        {FEATURE_GROUPS.map((g) => (
                          <span key={g.title} className="feat-group" title={g.feats.join(", ")}>
                            <span className="feat-group-name">{g.title}:</span>{" "}
                            {g.feats.map((f) => (
                              <span key={f} className="feat-chip" title={f}>
                                {r.features[f]?.toFixed(2)}
                              </span>
                            ))}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}

          <p className="muted small">
            The bars in the focus view estimate <b>which move the expert teacher would choose</b>{" "}
            (calibrated: 80% means ~80% teacher agreement) — not survival odds. Orange “mask”
            badges mark safety interventions that prevented a fatal move; they are counted and
            shown separately from raw model skill in the Showdown tab. The exact row the model
            read this tick is shown under the focused board.
          </p>
        </div>
      )}
    </div>
  );
}

import { useEffect, useMemo, useState } from "react";
import { controlSession, contextSample, getSession, listSessions, startSession } from "./api";
import { BoardCanvas } from "./BoardCanvas";
import { IconPause, IconPlay, IconStep, IconStop } from "./icons";
import { ProbBars } from "./ProbBars";
import type { BoardDecision, ContextRecord, SessionRecord } from "./types";
import { useSessionStream } from "./useSessionStream";

// ---------------------------------------------------------------------------
// Launcher
// ---------------------------------------------------------------------------

export function SessionLauncher({
  contexts,
  onStarted,
}: {
  contexts: ContextRecord[];
  onStarted: (session: SessionRecord) => void;
}) {
  const [contextId, setContextId] = useState("");
  const [policy, setPolicy] = useState("assisted");
  const [nBoards, setNBoards] = useState(4);
  const [tps, setTps] = useState(8);
  const [seed, setSeed] = useState("");
  const [label, setLabel] = useState("");
  const [abstain, setAbstain] = useState(0.35);
  const [nEst, setNEst] = useState(8);
  const [busy, setBusy] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [err, setErr] = useState("");

  useEffect(() => {
    if (!contextId && contexts.length) {
      // smallest context first — the demo default (lightest memory)
      const smallest = [...contexts].sort((a, b) => a.n_examples - b.n_examples)[0];
      setContextId(smallest.id);
    }
  }, [contexts, contextId]);

  async function launch(overrides?: Partial<Parameters<typeof startSession>[0]>) {
    if (!contextId) return;
    setBusy(true);
    setErr("");
    try {
      const { session } = await startSession({
        context_id: contextId,
        policy,
        n_boards: nBoards,
        ticks_per_second: tps,
        abstention_threshold: abstain,
        n_estimators: nEst,
        ...(seed.trim() ? { seed: Number(seed) } : {}),
        ...(label.trim() ? { label } : {}),
        ...overrides,
      });
      onStarted(session);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  if (!contexts.length) {
    return (
      <div className="card launch-card">
        <h3>New session</h3>
        <p className="muted">No contexts yet — build one in the <b>Contexts</b> tab first.</p>
      </div>
    );
  }

  return (
    <div className="card launch-card">
      <h3>Start a demo</h3>
      <p className="muted small">
        TabICL reads each board as one tabular row (35 features) and picks the move —
        no task-specific training, just in-context learning from the context's labeled examples.
      </p>
      <button className="primary big" disabled={busy} onClick={() => launch({ n_boards: 4, policy: "assisted" })}>
        {busy ? "Preparing context (KV cache)…" : <><IconPlay /> Start demo — 4 boards, assisted</>}
      </button>
      {err && <div className="error">{err}</div>}

      <button className="link-toggle" onClick={() => setShowAdvanced((v) => !v)}>
        {showAdvanced ? "▾ Hide options" : "▸ Custom session…"}
      </button>

      {showAdvanced && (
        <div className="launch-grid">
          <label>
            Context
            <select value={contextId} onChange={(e) => setContextId(e.target.value)}>
              {contexts.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.id.slice(0, 8)} · {c.n_examples} rows
                </option>
              ))}
            </select>
          </label>
          <label>
            Policy
            <select value={policy} onChange={(e) => setPolicy(e.target.value)}>
              <option value="pure">pure (raw model, no mask)</option>
              <option value="assisted">assisted (safety mask)</option>
              <option value="assisted_abstention">assisted + abstention</option>
            </select>
          </label>
          <label>
            Boards (1–36)
            <input
              type="number" min={1} max={36} value={nBoards}
              onChange={(e) => setNBoards(Math.max(1, Math.min(36, Number(e.target.value) || 1)))}
            />
          </label>
          <label>
            Ticks/s (0.5–20)
            <input
              type="number" min={0.5} max={20} step={0.5} value={tps}
              onChange={(e) => setTps(Math.max(0.5, Math.min(20, Number(e.target.value) || 8)))}
            />
          </label>
          <label>
            Seed (optional)
            <input value={seed} onChange={(e) => setSeed(e.target.value)} placeholder="random" />
          </label>
          <label>
            Label
            <input value={label} onChange={(e) => setLabel(e.target.value)} placeholder={`${policy} × ${nBoards}`} />
          </label>
          <label title="assisted+abstention only: teacher fallback below this max probability">
            Abstention threshold
            <input
              type="number" min={0.05} max={0.95} step={0.05} value={abstain}
              onChange={(e) => setAbstain(Number(e.target.value) || 0.35)}
            />
          </label>
          <label title="TabICL ensemble size (more = smoother, slower)">
            n_estimators
            <input
              type="number" min={1} max={32} value={nEst}
              onChange={(e) => setNEst(Math.max(1, Math.min(32, Number(e.target.value) || 8)))}
            />
          </label>
          <div className="launch-actions">
            <button className="primary" disabled={busy} onClick={() => launch()}>
              {busy ? "Preparing…" : "Start custom session"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Live arena: grid + focus + controls + stats
// ---------------------------------------------------------------------------

export function Arena({
  sessionId,
  session,
  rulesWidth,
  rulesHeight,
}: {
  sessionId: string;
  session: SessionRecord | null;
  rulesWidth: number;
  rulesHeight: number;
}) {
  const stream = useSessionStream(sessionId);
  const [focus, setFocus] = useState<number | null>(null);
  const [tpsInput, setTpsInput] = useState<string>("8");
  const [abstainInput, setAbstainInput] = useState<string>("0.35");

  // sync the threshold box when the session changes (the backend clamps to
  // [0.05, 0.95]; live adjustments echo back through the session record)
  useEffect(() => {
    if (session) setAbstainInput(String(session.abstention_threshold ?? 0.35));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session?.id]);

  useEffect(() => {
    if (focus === null && stream.frames.length) setFocus(stream.frames[0].id);
    if (focus !== null && stream.frames.length && !stream.frames.some((f) => f.id === focus)) {
      setFocus(stream.frames[0].id);
    }
  }, [stream.frames, focus]);

  const focusFrame = useMemo(
    () => stream.frames.find((f) => f.id === focus) ?? null,
    [stream.frames, focus],
  );
  const focusDecision: BoardDecision | null = focus !== null ? stream.decisions[focus] ?? null : null;
  const trail = useMemo(
    () => stream.decisionTrail.filter((t) => t.boardId === focus).slice(-24).reverse(),
    [stream.decisionTrail, focus],
  );

  // control failures used to go to the console only — in the UI the buttons
  // just looked dead. They render inline under the controls now.
  const [ctrlErr, setCtrlErr] = useState("");

  async function ctrl(action: "pause" | "resume" | "step" | "stop") {
    setCtrlErr("");
    try {
      await controlSession(sessionId, action);
    } catch (e) {
      setCtrlErr(e instanceof Error ? e.message : String(e));
    }
  }

  async function speed() {
    const tps = Number(tpsInput);
    if (!Number.isFinite(tps)) return;
    setCtrlErr("");
    try {
      await controlSession(sessionId, "speed", Math.max(0.5, Math.min(20, tps)));
    } catch (e) {
      setCtrlErr(e instanceof Error ? e.message : String(e));
    }
  }

  async function setAbstention() {
    const t = Number(abstainInput);
    if (!Number.isFinite(t)) return;
    setCtrlErr("");
    try {
      // the backend clamps too — this is just client-side UX hygiene
      await controlSession(sessionId, "abstention", undefined, Math.max(0.05, Math.min(0.95, t)));
    } catch (e) {
      setCtrlErr(e instanceof Error ? e.message : String(e));
    }
  }

  if (!session) {
    return (
      <>
        <HowItWorks />
        <div className="card muted">Select or start a session to watch it live.</div>
      </>
    );
  }

  const cols = Math.ceil(Math.sqrt(stream.frames.length || session.n_boards));

  const howItWorks = <HowItWorks contextId={session.context_id} />;

  return (
    <div className="arena">
      <div className="arena-left">
        {howItWorks}
        <div className="card">
          <div className="arena-head">
            <span className={`dot ${stream.status}`} />
            <b>{session.label || session.policy}</b>
            <span className="muted">
              tick {stream.tick} · {stream.boardsAlive ?? "?"}/{session.n_boards} alive ·{" "}
              {stream.actualTps ? `${stream.actualTps.toFixed(1)} tps` : "—"} ·{" "}
              {stream.lastTickLatencyMs !== null ? `${stream.lastTickLatencyMs.toFixed(0)}ms/tick` : "—"}
            </span>
            <span className={`ws ${stream.connected ? "on" : "off"}`}>
              {stream.connected ? "WS ●" : "WS ○"}
            </span>
          </div>

          <div className="controls">
            <button onClick={() => ctrl("pause")} disabled={stream.status !== "running"}><IconPause /> Pause</button>
            <button onClick={() => ctrl("resume")} disabled={stream.status !== "paused"}><IconPlay /> Resume</button>
            <button onClick={() => ctrl("step")} disabled={stream.status !== "paused"}><IconStep /> Step</button>
            <span className="speed">
              <input
                value={tpsInput} onChange={(e) => setTpsInput(e.target.value)}
                style={{ width: 60 }} title="ticks per second"
              />
              <button onClick={speed}>Set speed</button>
            </span>
            {session.policy === "assisted_abstention" && (
              <span
                className="speed"
                title="teacher fallback below this max probability — applies from the next tick"
              >
                <input
                  value={abstainInput}
                  onChange={(e) => setAbstainInput(e.target.value)}
                  style={{ width: 48 }}
                  aria-label="abstention threshold"
                />
                <button onClick={setAbstention}>Set threshold</button>
              </span>
            )}
            <button className="danger" onClick={() => ctrl("stop")}><IconStop /> Stop</button>
            <a
              className="btn-link"
              href={`/api/v1/sessions/${sessionId}/episodes`}
              target="_blank" rel="noreferrer"
            >
              Episodes JSON ↗
            </a>
          </div>
          {ctrlErr && <div className="error">{ctrlErr}</div>}
        </div>

        <div className="board-grid" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
          {stream.frames.map((f) => (
            <button
              key={f.id}
              className={`board-cell ${f.id === focus ? "focused" : ""} ${f.alive ? "" : "dead"}`}
              onClick={() => setFocus(f.id)}
              title={`board ${f.id}`}
            >
              <BoardCanvas frame={f} width={rulesWidth} height={rulesHeight} dimmed={!f.alive} />
              <div className="board-cell-meta">
                <span>#{f.id}</span>
                <span className={f.alive ? "muted" : "dead-text"}>
                  {f.alive ? `🍎 ${f.score}` : `${f.outcome || "dead"} · ${f.score}`}
                </span>
              </div>
              {stream.decisions[f.id]?.mask_intervened && (
                <span className="flag mask" title="mask intervention this tick">mask</span>
              )}
              {stream.decisions[f.id]?.fallback_used && (
                <span className="flag fallback" title="teacher fallback this tick">fb</span>
              )}
              {stream.decisions[f.id]?.abstained && (
                <span className="flag abstain" title="abstained → teacher move">abst</span>
              )}
            </button>
          ))}
        </div>
      </div>

      <div className="arena-right">
        <div className="card focus-card">
          {focusFrame ? (
            <>
              <h3>Board #{focusFrame.id} — focus</h3>
              <BoardCanvas frame={focusFrame} width={rulesWidth} height={rulesHeight} pixelSize={16} />
              <div className="focus-meta">
                <span>tick {focusFrame.tick}</span>
                <span>len {focusFrame.length}</span>
                <span>apples {focusFrame.score}</span>
                <span>dir {focusFrame.dir}</span>
                <span className={focusFrame.alive ? "muted" : "dead-text"}>
                  {focusFrame.alive ? "alive" : focusFrame.outcome}
                </span>
              </div>
              {focusDecision ? (
                <>
                  <ProbBars decision={focusDecision} />
                  <div className="decision-flags">
                    <span>raw move: <b>{focusDecision.raw_move}</b></span>
                    <span>applied: <b>{focusDecision.applied_move}</b></span>
                    {focusDecision.mask_intervened && <span className="chip mask-chip">mask intervened</span>}
                    {focusDecision.fallback_used && <span className="chip fb-chip">teacher fallback</span>}
                    {focusDecision.abstained && <span className="chip abstain-chip">abstained</span>}
                    {focusDecision.teacher_move && (
                      <span className="muted">teacher would: {focusDecision.teacher_move}</span>
                    )}
                  </div>
                  <h4>Recent moves (newest first)</h4>
                  <div className="trail">
                    {trail.map((t, i) => (
                      <span key={i} className="trail-entry">
                        <span className="muted">{t.tick}</span>
                        <b>{t.move}</b>
                        {t.entry.mask_intervened && <sup title="mask">m</sup>}
                        {t.entry.fallback_used && <sup title="fallback">f</sup>}
                        {t.entry.abstained && <sup title="abstained">a</sup>}
                      </span>
                    ))}
                    {!trail.length && <span className="muted">no decisions yet…</span>}
                  </div>

                  <RowTheModelRead decision={focusDecision} />
                </>
              ) : (
                <div className="muted">waiting for a decision on this board…</div>
              )}
            </>
          ) : (
            <div className="muted">no frames yet…</div>
          )}
        </div>

        <StatsPanel metrics={stream.metrics} events={stream.events} />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Stats panel
// ---------------------------------------------------------------------------

export function StatsPanel({
  metrics,
  events,
}: {
  metrics: ReturnType<typeof useSessionStream>["metrics"];
  events: ReturnType<typeof useSessionStream>["events"];
}) {
  return (
    <div className="card">
      <h3>Session stats</h3>
      {!metrics ? (
        <div className="muted">waiting for metrics…</div>
      ) : (
        <>
          <div className="stats-grid">
            <Stat label="ticks" value={metrics.ticks_total} />
            <Stat label="batch size avg" value={metrics.batch_size_avg?.toFixed(1) ?? "—"} />
            <Stat label="p50 / p95 / p99 tick ms"
              value={
                metrics.tick_latency_ms.p50 !== null
                  ? `${metrics.tick_latency_ms.p50?.toFixed(1)} / ${metrics.tick_latency_ms.p95?.toFixed(1)} / ${metrics.tick_latency_ms.p99?.toFixed(1)}`
                  : "—"
              } />
            <Stat label="SLO budget" value={`${metrics.slo.tick_budget_ms.toFixed(1)} ms`} />
            <Stat
              label="SLO violations"
              value={`${metrics.slo.violations}${metrics.slo.violation_rate !== null ? ` (${(metrics.slo.violation_rate * 100).toFixed(1)}%)` : ""}`}
            />
            <Stat label="mask interventions" value={metrics.counters.mask_interventions} />
            <Stat label="teacher fallbacks" value={metrics.counters.fallbacks} />
          </div>

          <h4>Tick phases (p50 ms)</h4>
          <div className="phases">
            {Object.entries(metrics.tick_phases_ms).map(([phase, pts]) => (
              <div key={phase} className="phase">
                <span>{phase}</span>
                <b>{pts.p50 !== null ? pts.p50.toFixed(2) : "—"}</b>
              </div>
            ))}
          </div>
        </>
      )}

      <h4>Event log</h4>
      <div className="events">
        {events.length === 0 && <div className="muted">no events yet…</div>}
        {[...events].reverse().map((e, i) => (
          <div key={i} className={`event ${e.kind}`}>
            <span className="muted">{new Date(e.at).toLocaleTimeString()}</span>{" "}
            {e.text}
          </div>
        ))}
      </div>
    </div>
  );
}

function Stat({ label, value, note }: { label: string; value: string | number; note?: string }) {
  return (
    <div className="stat" title={note}>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Session list (left rail in App)
// ---------------------------------------------------------------------------

export function SessionList({
  onPick,
  activeId,
  refreshKey,
}: {
  onPick: (session: SessionRecord & { live?: boolean }) => void;
  activeId: string | null;
  refreshKey: number;
}) {
  const [sessions, setSessions] = useState<(SessionRecord & { live?: boolean })[]>([]);

  useEffect(() => {
    let cancelled = false;
    listSessions()
      .then((r) => !cancelled && setSessions(r.sessions))
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [refreshKey]);

  return (
    <div className="session-list">
      {sessions.map((s) => (
        <button
          key={s.id}
          className={`session-item ${s.id === activeId ? "active" : ""}`}
          onClick={() => onPick(s)}
        >
          <span className={`dot ${s.state?.status ?? s.status}`} />
          <div className="session-item-text">
            <b>{s.label || s.policy}</b>
            <span className="muted">
              {s.live ? `live · ${s.state?.tick ?? 0} ticks` : s.status} · {s.n_boards} boards ·{" "}
              {s.ticks_per_second} tps
            </span>
          </div>
        </button>
      ))}
      {!sessions.length && <div className="muted">no sessions yet</div>}
    </div>
  );
}

/** Convenience: fetch a session once. */
export async function fetchSession(id: string) {
  const { session } = await getSession(id);
  return session;
}
