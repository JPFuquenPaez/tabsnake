// Replay modal (design §4.10 / §5): tick-by-tick replay of recorded APPLIED
// MOVES re-run through the deterministic engine. "Bit-exact" refers to the
// move sequence — not identical GPU inference (design §5).

import { useEffect, useMemo, useState } from "react";
import { episodeReplay, sessionEpisodes } from "./api";
import { BoardCanvas } from "./BoardCanvas";
import type { EpisodeRecord, ReplayResponse, SessionRecord } from "./types";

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

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const r = await sessionEpisodes(session.id);
        if (!cancelled) setEpisodes(r.episodes);
      } catch (e) {
        if (!cancelled) setErr(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      cancelled = true;
    };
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

  const current = useMemo(
    () => (replay ? replay.ticks[Math.min(tickIdx, replay.ticks.length - 1)] : null),
    [replay, tickIdx],
  );

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h3>Episodes & replay — {session.label || session.policy}</h3>
          <button onClick={onClose}>✕ close</button>
        </div>

        {err && <div className="error">{err}</div>}

        <div className="replay-body">
          <div className="episode-list">
            <h4>Episodes ({episodes?.length ?? 0})</h4>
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
                        <button onClick={() => loadReplay(ep)}>▶ replay</button>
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
                  <button onClick={() => setPlaying((p) => !p)} disabled={replay.ticks.length === 0}>
                    {playing ? "⏸" : "▶"}
                  </button>
                  <button onClick={() => setTickIdx(0)} disabled={tickIdx === 0}>⏮</button>
                  <button
                    onClick={() => setTickIdx((i) => Math.max(0, i - 1))}
                    disabled={tickIdx === 0}
                  >
                    ←
                  </button>
                  <button
                    onClick={() => setTickIdx((i) => Math.min(replay.ticks.length - 1, i + 1))}
                    disabled={tickIdx >= replay.ticks.length - 1}
                  >
                    →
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
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
