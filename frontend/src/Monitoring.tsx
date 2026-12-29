// Monitoring tab (design §7): runtime info, worker status, per-session
// metrics, SLO + counters. Auto-refreshes every 3s while visible.

import { useEffect, useState } from "react";
import { monitoring } from "./api";
import type { MonitoringPayload } from "./types";

// Stat values may be objects (worker.contexts is a dict of warm estimators) —
// String() alone would render "[object Object]".
const fmt = (v: unknown): string =>
  v !== null && typeof v === "object" ? JSON.stringify(v) : String(v);

export function Monitoring() {
  const [data, setData] = useState<MonitoringPayload | null>(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    let cancelled = false;
    const tick = async () => {
      try {
        const d = await monitoring();
        if (!cancelled) {
          setData(d);
          setErr("");
        }
      } catch (e) {
        if (!cancelled) setErr(e instanceof Error ? e.message : String(e));
      }
    };
    void tick();
    const id = setInterval(tick, 3000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  return (
    <div className="tab-panel">
      <div className="card">
        <h3>Runtime</h3>
        {!data ? (
          <div className="muted">{err || "loading…"}</div>
        ) : (
          <div className="stats-grid">
            {Object.entries(data.runtime).map(([k, v]) => (
              <div key={k} className="stat">
                <div className="stat-label">{k}</div>
                <div className="stat-value">{fmt(v)}</div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="card">
        <h3>Inference worker</h3>
        {!data ? (
          <div className="muted">loading…</div>
        ) : Object.keys(data.worker).length === 0 ? (
          <div className="muted">no worker details</div>
        ) : (
          <div className="stats-grid">
            {Object.entries(data.worker).map(([k, v]) => (
              <div key={k} className="stat">
                <div className="stat-label">{k}</div>
                <div className="stat-value">{fmt(v)}</div>
              </div>
            ))}
          </div>
        )}
      </div>

      {data && Object.keys(data.sessions).length > 0 && (
        <div className="card">
          <h3>Live sessions</h3>
          {Object.entries(data.sessions).map(([id, m]) => (
            <div key={id} className="session-metrics">
              <b>{id.slice(0, 8)}</b>
              <span className="muted">
                {m.ticks_total} ticks · p50 {m.tick_latency_ms.p50?.toFixed(1) ?? "—"}ms · p95{" "}
                {m.tick_latency_ms.p95?.toFixed(1) ?? "—"}ms · {m.counters.mask_interventions} mask ·{" "}
                {m.counters.fallbacks} fallbacks ·{" "}
                {m.slo.violations} SLO violations
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
