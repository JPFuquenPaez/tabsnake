// Typed fetch client for the FastAPI backend (design §6 API surface).
// Dev: Vite proxies /api → http://127.0.0.1:8000 (vite.config.ts).

import type {
  CalibrationReport,
  ContextRecord,
  EpisodeRecord,
  ExplainResponse,
  LeaderboardError,
  LeaderboardRow,
  MonitoringPayload,
  ReplayResponse,
  SessionRecord,
} from "./types";

const BASE = "/api/v1";

class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail ?? JSON.stringify(body);
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

function qs(params: Record<string, string | number | boolean | undefined | null>): string {
  const entries = Object.entries(params).filter(([, v]) => v !== undefined && v !== null);
  if (!entries.length) return "";
  return "?" + entries.map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`).join("&");
}

// -- contexts ----------------------------------------------------------------

export function listContexts() {
  return request<{ contexts: ContextRecord[] }>("/contexts");
}

export function getContext(id: string) {
  return request<{ context: ContextRecord }>(`/contexts/${id}`);
}

export interface ContextSample {
  context_id: string;
  schema_version: string;
  n_examples: number;
  feature_names: string[];
  rows: { features: Record<string, number>; label: string }[];
}

export function contextSample(id: string, n = 5) {
  return request<ContextSample>(`/contexts/${id}/sample?n=${n}`);
}

export function buildContext(params: {
  n_episodes?: number;
  total_budget?: number;
  max_class_share?: number;
  seed?: number;
  width?: number;
  height?: number;
  step_limit?: number;
}) {
  return request<{ context: ContextRecord }>(`/contexts${qs(params)}`, { method: "POST" });
}

export function calibration(ctxId: string) {
  return request<CalibrationReport>(`/contexts/${ctxId}/calibration`, { method: "POST" });
}

// -- sessions ----------------------------------------------------------------

export async function listSessions() {
  // The API nests each entry under "session". For a live session the
  // record fields are merged into that object together with live/state/
  // metrics (live sits INSIDE session; only the single-session endpoint
  // puts it beside). Unwrap here so consumers get real SessionRecords —
  // the rail used to consume the wrapper objects directly, so every
  // label/key read undefined: session items rendered as "· boards · tps"
  // and React warned about missing keys.
  const r = await request<{
    sessions: {
      session: SessionRecord & { live?: boolean; state?: unknown };
      live?: boolean;
    }[];
  }>("/sessions");
  return {
    sessions: r.sessions.map((x) => ({ ...x.session, live: x.session.live ?? x.live })),
  };
}

export function getSession(id: string) {
  return request<{ session: SessionRecord }>(`/sessions/${id}`);
}

export function startSession(params: {
  context_id: string;
  policy: string;
  n_boards?: number;
  ticks_per_second?: number;
  abstention_threshold?: number;
  seed?: number;
  label?: string;
  width?: number;
  height?: number;
  step_limit?: number;
  wrap?: boolean;
  n_estimators?: number;
  temperature?: number;
}) {
  return request<{ session: SessionRecord }>(`/sessions${qs(params)}`, { method: "POST" });
}

export function controlSession(
  id: string,
  action: "pause" | "resume" | "step" | "speed" | "abstention" | "stop",
  tps?: number,
  threshold?: number,
) {
  return request<{ ok: boolean; status: string; tps: number; abstention_threshold: number }>(
    `/sessions/${id}/control${qs({ action, tps, threshold })}`,
    { method: "POST" },
  );
}

export function sessionEpisodes(id: string) {
  return request<{ episodes: EpisodeRecord[] }>(`/sessions/${id}/episodes`);
}

export function episodeReplay(compositeId: string) {
  return request<ReplayResponse>(`/episodes/${encodeURIComponent(compositeId)}/replay`);
}

export function episodeExplain(compositeId: string, tick: number) {
  return request<ExplainResponse>(
    `/episodes/${encodeURIComponent(compositeId)}/explain${qs({ tick })}`,
  );
}

// -- leaderboard / monitoring / health ----------------------------------------

export function leaderboard(params: { seed_suite?: number; n_boards?: number; max_ticks?: number }) {
  return request<{
    leaderboard: LeaderboardRow[];
    seed_suite: number;
    n_boards: number;
    errors?: LeaderboardError[];
  }>(
    `/leaderboard${qs(params)}`,
  );
}

export function monitoring() {
  return request<MonitoringPayload>("/monitoring");
}

export function health() {
  return request<{ ok: boolean; schema_version: string; n_features: number; contexts: number; sessions: number }>("/health");
}
