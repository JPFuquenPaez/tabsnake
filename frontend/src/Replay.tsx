// Replay modal (design §4.10 / §5): tick-by-tick replay of recorded APPLIED
// MOVES re-run through the deterministic engine. "Bit-exact" refers to the
// move sequence — not identical GPU inference (design §5).
//
// Each tick also surfaces its STORED decision (raw/masked probabilities,
// raw vs applied move, mask/fallback flags) plus the teacher's move
// recomputed at that exact state — scrubbing shows WHY the model did what
// it did and where it disagreed with the expert. "Explain this tick"
// fetches SHAP feature attributions for the tick's decision (needs the
// context warm and the science extras installed; failures render inline).

import { useEffect, useMemo, useState } from "react";
import { episodeExplain, episodeReplay, sessionEpisodes } from "./api";
import { BoardCanvas } from "./BoardCanvas";
import { ProbBars } from "./ProbBars";
import {
  IconChevronLeft,
  IconChevronRight,
  IconPause,
  IconPlay,
  IconRewind,
  IconX,
} from "./icons";
import type {
  EpisodeRecord,
  ExplainResponse,
  ReplayResponse,
  SessionRecord,
} from "./types";

export function ReplayBrowser({
  session,
  rulesWidth,
  rulesHeight,
  onClose,
}: {
  session: SessionRecord;
  rulesWidth: number;
  rulesHeight: number;
  onClose: () => void;
}) {
  const [episodes, setEpisodes] = useState<EpisodeRecord[] | null>(null);
  const [replay, setReplay] = useState<ReplayResponse | null>(null);
  const [tickIdx, setTickIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [err, setErr] = useState("");
  const [shap, setShap] = useState<ExplainResponse | null>(null);
  const [shapClass, setShapClass] = useState("");
  const [shapErr, setShapErr] = useState("");
  const [shapBusy, setShapBusy] = useState(false);

  async function loadEpisodes() {
    setErr("");
    try {
      const r = await sessionEpisodes(session.id);
      setEpisodes(r.episodes);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  useEffect(() => {
    void loadEpisodes();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session.id]);

  // playback timer
  useEffect(() => {
    if (!playing || !replay) return;
    if (tickIdx >= replay.ticks.length - 1) {
      setPlaying(false);
      return;
    }
    const id = setTimeout(() => setTickIdx((i) => i + 1), 120);
    return () => clearTimeout(id);
  }, [playing, tickIdx, replay]);

  // a different tick or board invalidates the SHAP waterfall
  useEffect(() => {
    setShap(null);
    setShapErr("");
  }, [tickIdx, replay?.episode_id]);

  // keyboard: space play/pause · ←/→ step · home first tick · esc close.
  // Focused inputs (the scrubber slider) keep their native key behavior.
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === "Escape") {
        onClose();
        return;
      }
      if (!replay) return;
      if (e.key === " ") {
        e.preventDefault();
        if (tickIdx < replay.ticks.length - 1) setPlaying((p) => !p);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        setPlaying(false);
        setTickIdx((i) => Math.max(0, i - 1));
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setPlaying(false);
        setTickIdx((i) => Math.min(replay.ticks.length - 1, i + 1));
      } else if (e.key === "Home") {
        e.preventDefault();
        setPlaying(false);
        setTickIdx(0);
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [replay, tickIdx, onClose]);

  async function loadReplay(ep: EpisodeRecord) {
    setErr("");
    try {
      const r = await episodeReplay(`${session.id}:${ep.board_index}`);
      setReplay(r);
      setTickIdx(0);
      setPlaying(true);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  async function loadExplain() {
    if (!replay) return;
    // Inspecting a tick means inspecting THIS tick: stop playback first —
    // each tick change invalidates the waterfall, so an auto-playing
    // replay would wipe the result within 120ms of it arriving.
    setPlaying(false);
    setShapErr("");
    setShapBusy(true);
    try {
      const r = await episodeExplain(`${session.id}:${replay.board_index}`, tickIdx);
      setShap(r);
      // default the waterfall to the move the model actually wanted
      setShapClass(r.decision.raw_move);
    } catch (e) {
      setShap(null);
      setShapErr(e instanceof Error ? e.message : String(e));
    } finally {
      setShapBusy(false);
    }
  }

  const current = useMemo(
    () => (replay ? replay.ticks[Math.min(tickIdx, replay.ticks.length - 1)] : null),
    [replay, tickIdx],
  );

  // top SHAP contributors for the selected class: values[row][feature][class]
  const shapRows = useMemo(() => {
    if (!shap) return null;
    const cls = shap.shap.classes.indexOf(shapClass);
    if (cls < 0 || !shap.shap.values[0]) return null;
    const contribs = shap.shap.values[0].map((perFeature, fi) => ({
      feature: shap.shap.feature_names[fi] ?? `f${fi}`,
      value: perFeature[cls] ?? 0,
    }));
    const max = Math.max(...contribs.map((c) => Math.abs(c.value)), 1e-9);
    return {
      max,
      rows: [...contribs].sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 10),
    };
  }, [shap, shapClass]);

  const dec = current?.decision ?? null;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h3>Episodes & replay — {session.label || session.policy}</h3>
          <button onClick={onClose}><IconX /> close</button>
        </div>

        {err && <div className="error">{err}</div>}

        <div className="replay-body">
          <div className="episode-list">
            <h4>
              Episodes ({episodes?.length ?? 0}){" "}
              <button className="ep-refresh" onClick={() => void loadEpisodes()}>
                refresh
              </button>
            </h4>
            {episodes !== null && episodes.length === 0 && (
              <div className="muted small">
                no episodes yet — episode records land when the session stops
              </div>
            )}
            {episodes === null ? (
              <div className="muted">loading…</div>
            ) : (
              <table className="lb-table">
                <thead>
                  <tr>
                    <th>board</th>
                    <th>apples</th>
                    <th>survival</th>
                    <th>outcome</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  {episodes.map((ep) => (
                    <tr key={ep.id} className={replay && replay.board_index === ep.board_index ? "sel" : ""}>
                      <td>#{ep.board_index}</td>
                      <td className="num">{ep.apples}</td>
                      <td className="num">{ep.survival_ticks}</td>
                      <td>{ep.outcome}</td>
                      <td>
                        <button onClick={() => loadReplay(ep)}><IconPlay /> replay</button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          <div className="replay-view">
            {!replay ? (
              <div className="muted">pick an episode to replay</div>
            ) : (
              <>
                <BoardCanvas
                  frame={current?.frame ?? replay.final}
                  width={rulesWidth}
                  height={rulesHeight}
                  pixelSize={16}
                />
                <div className="replay-controls">
                  <button
                    onClick={() => setPlaying((p) => !p)}
                    disabled={replay.ticks.length === 0}
                    aria-label={playing ? "pause replay" : "play replay"}
                  >
                    {playing ? <IconPause size={14} /> : <IconPlay size={14} />}
                  </button>
                  <button
                    onClick={() => setTickIdx(0)}
                    disabled={tickIdx === 0}
                    aria-label="jump to first tick"
                  >
                    <IconRewind size={14} />
                  </button>
                  <button
                    onClick={() => setTickIdx((i) => Math.max(0, i - 1))}
                    disabled={tickIdx === 0}
                    aria-label="previous tick"
                  >
                    <IconChevronLeft size={14} />
                  </button>
                  <button
                    onClick={() => setTickIdx((i) => Math.min(replay.ticks.length - 1, i + 1))}
                    disabled={tickIdx >= replay.ticks.length - 1}
                    aria-label="next tick"
                  >
                    <IconChevronRight size={14} />
                  </button>
                  <input
                    type="range"
                    min={0}
                    max={Math.max(0, replay.ticks.length - 1)}
                    value={tickIdx}
                    onChange={(e) => {
                      setPlaying(false);
                      setTickIdx(Number(e.target.value));
                    }}
                    style={{ flex: 1 }}
                  />
                  <span className="muted">
                    tick {tickIdx + 1}/{replay.ticks.length} · move {current?.move ?? "—"}
                  </span>
                </div>
                <div className="muted small">
                  space play/pause · ← → step · home first tick · esc close
                </div>

                {/* per-tick decision — the stored record, not a re-run */}
                {dec ? (
                  <div className="replay-decision">
                    <div className="decision-flags">
                      <span className="muted">tick {dec.tick} decision</span>
                      <span>
                        {dec.raw_move}
                        {dec.applied_move !== dec.raw_move && ` → ${dec.applied_move} (applied)`}
                      </span>
                      {dec.mask_intervened && <span className="chip mask-chip">mask intervened</span>}
                      {dec.fallback_used && <span className="chip fb-chip">teacher fallback</span>}
                      {dec.zero_mass && <span className="chip abstain-chip">zero mass</span>}
                      {dec.tick_latency_ms > 0 && (
                        <span className="muted">{dec.tick_latency_ms.toFixed(0)} ms</span>
                      )}
                    </div>
                    <ProbBars decision={dec} />
                    <div className="decision-flags">
                      <span className="muted">teacher at this state</span>
                      <span>{current?.teacher_move}</span>
                      {current && dec.applied_move !== current.teacher_move ? (
                        <span className="chip disagree-chip">model ≠ teacher</span>
                      ) : (
                        <span className="chip agree-chip">agrees with teacher</span>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="muted">
                    no decision recorded at tick {tickIdx} — the batch was discarded before
                    being recorded
                  </div>
                )}

                {/* SHAP attribution for the current tick (explain endpoint) */}
                <div className="shap-panel">
                  <div className="decision-flags">
                    <button onClick={loadExplain} disabled={shapBusy || !dec}>
                      {shapBusy ? "computing SHAP…" : "explain this tick (SHAP)"}
                    </button>
                    {shap && (
                      <span className="muted">
                        attributions for
                        {shap.shap.classes.map((c) => (
                          <button
                            key={c}
                            className={"shap-class" + (c === shapClass ? " sel" : "")}
                            onClick={() => setShapClass(c)}
                          >
                            {c}
                          </button>
                        ))}
                      </span>
                    )}
                  </div>
                  {shapErr && <div className="error">{shapErr}</div>}
                  {shap && shapRows && (
                    <div>
                      {shapRows.rows.map((r) => (
                        <div key={r.feature} className="shap-row">
                          <span className="shap-feature" title={r.feature}>
                            {r.feature}
                          </span>
                          <div className="shap-track">
                            <div
                              className={r.value >= 0 ? "shap-bar pos" : "shap-bar neg"}
                              style={{ width: `${(Math.abs(r.value) / shapRows.max) * 100}%` }}
                            />
                          </div>
                          <span className="shap-num">
                            {r.value >= 0 ? "+" : ""}
                            {r.value.toFixed(3)}
                          </span>
                        </div>
                      ))}
                      <div className="probbars-legend">
                        green = pushes toward {shapClass} · red = against · top 10 of{" "}
                        {shap.shap.feature_names.length} features · base + Σ contributions = the
                        model's output score for that class
                      </div>
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
