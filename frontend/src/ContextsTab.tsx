// Contexts tab: list / build contexts, run the calibration report (reliability
// vs teacher-label target, design §4.8), and show class balance.

import { useCallback, useEffect, useState } from "react";
import { buildContext, calibration, listContexts } from "./api";
import type { CalibrationReport, ContextRecord } from "./types";

export function ContextsTab({ onChanged }: { onChanged: () => void }) {
  const [contexts, setContexts] = useState<ContextRecord[]>([]);
  const [busy, setBusy] = useState(false);
  const [building, setBuilding] = useState(false);
  const [err, setErr] = useState("");
  const [cal, setCal] = useState<{ id: string; report: CalibrationReport } | null>(null);
  const [openId, setOpenId] = useState<string | null>(null);

  // build form
  const [nEpisodes, setNEpisodes] = useState(200);
  const [budget, setBudget] = useState(4000);
  const [seed, setSeed] = useState(0);

  const refresh = useCallback(async () => {
    try {
      const r = await listContexts();
      setContexts(r.contexts);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  async function runCalibration(id: string) {
    setBusy(true);
    setErr("");
    setCal(null);
    try {
      const report = await calibration(id);
      setCal({ id, report });
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function build() {
    setBuilding(true);
    setErr("");
    try {
      await buildContext({ n_episodes: nEpisodes, total_budget: budget, seed });
      await refresh();
      onChanged();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBuilding(false);
    }
  }

  return (
    <div className="tab-panel">
      <div className="card">
        <h3>Contexts</h3>
        <p className="muted">
          A context is the labeled example set TabICL imitates (teacher moves over simulated
          episodes). Class budgeting keeps the label balance honest; same-row duplicates
          collapse, while distinct states that land on one row with <i>different</i> teacher
          labels are kept and flagged as representation aliases — the schema is lossy by
          design, and the record says so. Building runs headless episode simulation — takes a
          minute or two.
        </p>
        <div className="launch-grid">
          <label>
            Episodes
            <input type="number" min={20} max={2000} value={nEpisodes}
              onChange={(e) => setNEpisodes(Math.max(20, Math.min(2000, Number(e.target.value) || 200)))} />
          </label>
          <label>
            Total budget
            <input type="number" min={100} max={100000} value={budget}
              onChange={(e) => setBudget(Math.max(100, Number(e.target.value) || 4000))} />
          </label>
          <label>
            Seed
            <input type="number" min={0} value={seed}
              onChange={(e) => setSeed(Math.max(0, Number(e.target.value) || 0))} />
          </label>
        </div>
        <button className="primary" disabled={building} onClick={build}>
          {building ? "Simulating episodes…" : "Build context"}
        </button>
        {err && <div className="error">{err}</div>}
      </div>

      <div className="card">
        <h4>Available contexts</h4>
        <table className="lb-table ctx-table">
          <thead>
            <tr>
              <th>id</th>
              <th>rules</th>
              <th>strategy</th>
              <th>rows</th>
              <th>balance</th>
              <th>holdout</th>
              <th>calib</th>
              <th>flags</th>
              <th>built</th>
            </tr>
          </thead>
          <tbody>
            {contexts.map((c) => {
              // legacy JSON records may predate a field — never crash on them
              const warnings = c.warnings ?? [];
              const aliases = c.aliases ?? [];
              const partitions = c.partitions ?? {};
              const open = openId === c.id;
              return [
                <tr
                  key={c.id}
                  className={open ? "sel" : ""}
                  onClick={() => setOpenId(open ? null : c.id)}
                >
                  <td>{c.id.slice(0, 8)}</td>
                  <td className="muted small">
                    {c.rules_config && c.rules_config.width ? (
                      `${c.rules_config.width}×${c.rules_config.height}${c.rules_config.wrap ? " wrap" : ""}`
                    ) : (
                      <span title="legacy context — rules not recorded; treated as default 20×20">
                        legacy
                      </span>
                    )}
                  </td>
                  <td>{c.strategy}</td>
                  <td className="num">{c.n_examples}</td>
                  <td className="muted small">
                    {Object.entries(c.class_balance).map(([k, v]) => `${k}:${v}`).join(" ")}
                  </td>
                  <td className="num">{c.holdout_size}</td>
                  <td className="num">{c.calibration_size}</td>
                  <td>
                    {warnings.length + aliases.length === 0 ? (
                      <span className="muted">clean</span>
                    ) : (
                      <>
                        {warnings.length > 0 && (
                          <span className="chip warn-chip" title={warnings.join(" · ")}>
                            {warnings.length} warning{warnings.length > 1 ? "s" : ""}
                          </span>
                        )}{" "}
                        {aliases.length > 0 && (
                          <span
                            className="chip alias-chip"
                            title="distinct states that collapse onto one feature row with different teacher labels — kept and flagged, never silently deduplicated"
                          >
                            {aliases.length} alias{aliases.length > 1 ? "es" : ""}
                          </span>
                        )}
                      </>
                    )}
                  </td>
                  <td className="muted small">{c.built_at}</td>
                </tr>,
                open && (
                  <tr key={`${c.id}-detail`} className="ctx-detail-row">
                    <td colSpan={9}>
                      <div className="ctx-detail">
                        <div>
                          <b>partitions</b>{" "}
                          {Object.entries(partitions).length
                            ? Object.entries(partitions).map(([k, v]) => `${k}:${v}`).join(" · ")
                            : "—"}
                        </div>
                        <div>
                          <b>warnings</b> {warnings.length ? warnings.join(" · ") : "none"}
                        </div>
                        <div>
                          <b>aliases</b>{" "}
                          {aliases.length === 0 ? (
                            "none"
                          ) : (
                            <>
                              {aliases.length} row{aliases.length > 1 ? "s" : ""} where distinct
                              states collapse onto one feature row with different teacher labels
                              — e.g.{" "}
                              {aliases.slice(0, 3).map((a) => (
                                <code key={a.feature_hash}>
                                  {a.feature_hash.slice(0, 8)} → {a.moves.join(" vs ")}
                                </code>
                              ))}
                              {aliases.length > 3 ? ` (+${aliases.length - 3} more)` : ""}
                            </>
                          )}
                        </div>
                        <div className="muted small">
                          schema {c.schema_version} · {c.n_features} features · checkpoint{" "}
                          {c.checkpoint || "?"} · tabicl {c.tabicl_version || "?"} ·{" "}
                          {c.device || "?"} · {c.storage_uri}
                        </div>
                      </div>
                    </td>
                  </tr>
                ),
              ];
            })}
          </tbody>
        </table>
        {!contexts.length && <div className="muted">no contexts yet</div>}
        <div className="muted small">
          click a row for partitions, warnings, aliases and provenance
        </div>
      </div>

      <div className="card">
        <h4>Calibration — reliability vs teacher-label target</h4>
        <p className="muted">
          Does an 80% “up” mean the teacher chose “up” 80% of the time on similar states?
          That is the only target these probabilities estimate (design §1.2) — NOT survival.
          Requires a warm context (start a session first).
        </p>
        {contexts.length > 0 && (
          <div className="cal-actions">
            {contexts.map((c) => (
              <button key={c.id} disabled={busy} onClick={() => runCalibration(c.id)}>
                calibrate {c.id.slice(0, 8)}
              </button>
            ))}
          </div>
        )}
        {cal && (
          <div className="cal-report">
            <div className="cal-summary">
              Move-level accuracy vs teacher:{" "}
              <b>{(cal.report.accuracy_vs_teacher * 100).toFixed(2)}%</b> over {cal.report.n} states
            </div>
            <div className="cal-summary cal-stats">
              <span title="expected calibration error — confidence-weighted gap between claimed confidence and hit rate (10 buckets)">
                ECE <b>{cal.report.ece.toFixed(4)}</b>
              </span>
              <span title="multiclass Brier score over all four class probabilities — 0 is perfect, punishes confident mistakes">
                Brier <b>{cal.report.brier.toFixed(4)}</b>
              </span>
              <span title="mean −ln P(teacher's move) — punishes confident mistakes hardest">
                log-loss <b>{cal.report.log_loss.toFixed(4)}</b>
              </span>
            </div>
            <div className="cal-curve">
              {cal.report.reliability_curve.map((b) => (
                <div key={b.bucket} className="cal-bar" title={`bucket ${b.bucket}: ${b.n} states`}>
                  <div className="cal-bar-row">
                    <span className="muted">{b.bucket}</span>
                    <div className="cal-track">
                      <div className="cal-fill" style={{ width: `${b.accuracy * 100}%` }} />
                      <div
                        className="cal-ideal"
                        style={{ left: `${b.mean_confidence * 100}%` }}
                      />
                    </div>
                    <span className="num">{(b.accuracy * 100).toFixed(0)}%</span>
                  </div>
                </div>
              ))}
            </div>
            <div className="muted small">
              bar = empirical accuracy per confidence bucket · tick = ideal (confidence = accuracy)
            </div>
            <div className="rc-curve" role="img" aria-label="risk versus coverage">
              {cal.report.risk_coverage.map((p) => (
                <div
                  key={p.coverage}
                  className="rc-col"
                  title={`act on the top ${(p.coverage * 100).toFixed(0)}% most confident states (abstain below ${(p.threshold * 100).toFixed(0)}% confidence) → wrong on ${(p.risk * 100).toFixed(1)}% of them`}
                >
                  <div className="rc-bar" style={{ height: `${Math.max(p.risk * 100, 1.5)}%` }} />
                </div>
              ))}
            </div>
            <div className="muted small">
              risk-coverage: act only on the most confident states (left) → fewer but safer
              moves; act on everything (right) → risk = 1 − accuracy. This is the curve the
              abstention-threshold dial rides along.
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
