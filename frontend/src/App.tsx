// App shell: tabs (Arena / Showdown / Contexts / Monitoring), session rail,
// launcher, arena view, replay modal. Dark theme, monospace-flavored numbers.

import { useCallback, useEffect, useState } from "react";
import { Arena, SessionLauncher, SessionList, fetchSession } from "./Arena";
import { ContextsTab } from "./ContextsTab";
import { Monitoring } from "./Monitoring";
import { ReplayBrowser } from "./Replay";
import { Showdown } from "./Showdown";
import { listContexts } from "./api";
import { IconFilm } from "./icons";
import type { ContextRecord, SessionRecord } from "./types";

type Tab = "arena" | "showdown" | "contexts" | "monitoring";

const TABS: { key: Tab; label: string }[] = [
  { key: "arena", label: "Arena" },
  { key: "showdown", label: "Showdown" },
  { key: "contexts", label: "Contexts" },
  { key: "monitoring", label: "Monitoring" },
];

export default function App() {
  const [tab, setTab] = useState<Tab>("arena");
  const [contexts, setContexts] = useState<ContextRecord[]>([]);
  const [activeSession, setActiveSession] = useState<SessionRecord | null>(null);
  const [replayOpen, setReplayOpen] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

  const refreshContexts = useCallback(async () => {
    try {
      const r = await listContexts();
      setContexts(r.contexts);
    } catch {
      /* backend may be down — tabs show their own errors */
    }
  }, []);

  useEffect(() => {
    void refreshContexts();
  }, [refreshContexts]);

  const pickSession = useCallback(async (s: SessionRecord & { live?: boolean }) => {
    // live sessions: fetch the rich status payload (state + metrics)
    const fresh = await fetchSession(s.id).catch(() => null);
    setActiveSession(fresh ?? s);
    setTab("arena");
    setReplayOpen(false);
  }, []);

  const onSessionStarted = useCallback((s: SessionRecord) => {
    setActiveSession(s);
    setTab("arena");
    setRefreshKey((k) => k + 1);
  }, []);

  const rules = activeSession?.rules_config;
  const rulesWidth = rules?.width ?? 20;
  const rulesHeight = rules?.height ?? 20;

  return (
    <div className="app">
      <header className="app-head">
        <h1>
          TabICL Snake <span className="muted">— System One Game Decider</span>
        </h1>
        <nav className="tabs">
          {TABS.map((t) => (
            <button
              key={t.key}
              className={tab === t.key ? "tab active" : "tab"}
              onClick={() => setTab(t.key)}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>

      <div className="app-body">
        <aside className="rail">
          <SessionList onPick={pickSession} activeId={activeSession?.id ?? null} refreshKey={refreshKey} />
          {activeSession && (
            <button className="rail-replay" onClick={() => setReplayOpen(true)}>
              <IconFilm /> Episodes / Replay
            </button>
          )}
        </aside>

        <main className="main">
          {tab === "arena" && (
            <div className="arena-wrap">
              {activeSession ? (
                <Arena
                  sessionId={activeSession.id}
                  session={activeSession}
                  rulesWidth={rulesWidth}
                  rulesHeight={rulesHeight}
                />
              ) : (
                <div className="card muted">Select or start a session to watch it live.</div>
              )}
              <SessionLauncher contexts={contexts} onStarted={onSessionStarted} />
            </div>
          )}
          {tab === "showdown" && <Showdown />}
          {tab === "contexts" && <ContextsTab onChanged={refreshContexts} />}
          {tab === "monitoring" && <Monitoring />}
        </main>
      </div>

      {replayOpen && activeSession && (
        <ReplayBrowser
          session={activeSession}
          rulesWidth={rulesWidth}
          rulesHeight={rulesHeight}
          onClose={() => setReplayOpen(false)}
        />
      )}
    </div>
  );
}
