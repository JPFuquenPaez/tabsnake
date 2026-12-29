// Showdown tab (design §4.10): leaderboards across policies and baselines
// on fixed seed suites — random, teacher, and warm-context TabICL policies.

import { useState } from "react";
import { leaderboard } from "./api";
import type { LeaderboardError, LeaderboardRow } from "./types";

export function Showdown() {
  const [seedSuite, setSeedSuite] = useState(7);
  const [nBoards, setNBoards] = useState(36);
  const [maxTicks, setMaxTicks] = useState(200);
  const [rows, setRows] = useState<LeaderboardRow[] | null>(null);
  const [lbErrors, setLbErrors] = useState<LeaderboardError[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  async function run() {
    setBusy(true);
    setErr("");
    try {
      const res = await leaderboard({ seed_suite: seedSuite, n_boards: nBoards, max_ticks: maxTicks });
      setRows(res.leaderboard);
      setLbErrors(res.errors ?? []);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const sorted = rows ? [...rows].sort((a, b) => b.mean_apples - a.mean_apples) : null;

  return (
    <div className="tab-panel">
      <div className="card">
        <h3>Showdown — fixed seed suite</h3>
        <p className="muted">
          Every policy plays the same boards (seed suite {seedSuite}). Random, majority and
          teacher run headlessly; TabICL policies need a warm context (start a session first) —
          each warm context is evaluated under its own rules. Mask interventions and fallbacks
          are counted separately from raw skill.
        </p>
        <div className="launch-grid">
          <label>
            Seed suite
            <input type="number" min={0} value={seedSuite}
              onChange={(e) => setSeedSuite(Number(e.target.value) || 0)} />
          </label>
          <label>
            Boards
            <input type="number" min={1} max={36} value={nBoards}
              onChange={(e) => setNBoards(Math.max(1, Math.min(36, Number(e.target.value) || 36)))} />
          </label>
          <label>
            Max ticks
            <input type="number" min={10} max={2000} value={maxTicks}
              onChange={(e) => setMaxTicks(Math.max(10, Number(e.target.value) || 200))} />
          </label>
        </div>
        <button className="primary" disabled={busy} onClick={run}>
          {busy ? "Running suite…" : "Run showdown"}
        </button>
        {err && <div className="error">{err}</div>}
      </div>

      {lbErrors.length > 0 && (
        <div className="card">
          <h3>Evaluation errors</h3>
          {lbErrors.map((e, i) => (
            <div key={i} className="error">
              {e.source}
              {e.context ? ` · ${e.context}` : ""}
              {e.policy ? ` · ${e.policy}` : ""}: {e.error}
            </div>
          ))}
        </div>
      )}

      {sorted && (
        <div className="card">
          <h3>Leaderboard — seed suite {seedSuite} · {sorted[0]?.n_boards} boards</h3>
          <table className="lb-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Policy</th>
                <th>Mean apples ↑</th>
                <th>Mean survival ↑</th>
                <th>dead</th>
                <th>step-limit</th>
                <th>won</th>
                <th>mask int.</th>
                <th>fallbacks</th>
              </tr>
            </thead>
            <tbody>
              {sorted.map((r, i) => (
                <tr key={`${r.policy}-${r.context_id ?? "base"}`} className={r.policy === "teacher" ? "teacher-row" : ""}>
                  <td>{i + 1}</td>
                  <td>
                    <b>{r.policy}</b>
                    {r.rules && (
                      <div className="muted small">
                        {r.rules.width}×{r.rules.height}
                        {r.rules.wrap ? " · wrap" : ""}
                      </div>
                    )}
                    {r.note && <div className="muted small">{r.note}</div>}
                  </td>
                  <td className="num">{r.mean_apples.toFixed(2)}</td>
                  <td className="num">{r.mean_survival.toFixed(1)}</td>
                  <td className="num">{r.outcomes.dead}</td>
                  <td className="num">{r.outcomes.step_limit}</td>
                  <td className="num">{r.outcomes.won}</td>
                  <td className="num">{r.mask_interventions ?? "—"}</td>
                  <td className="num">{r.fallbacks ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            Probabilities estimate teacher-label agreement, not survival — see the Contexts tab
            for the calibration report.
          </p>
        </div>
      )}
    </div>
  );
}
