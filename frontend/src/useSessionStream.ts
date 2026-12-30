// WebSocket hook for /api/v1/sessions/{id}/stream (design §4.10).
//
// The backend may COALESCE frames under client lag (backpressure) — the last
// frame wins; simulation state is never lost (it lives server-side). The hook
// applies events to a compact UI state: latest frames, decisions, metrics,
// status, tick counters. A ring of recent events (fallbacks, overruns) is kept
// for the focus view's event log.

import { useEffect, useRef, useState } from "react";
import type { BoardDecision, Frame, MetricsSummary, Move, WsEvent } from "./types";

export interface StreamState {
  connected: boolean;
  status: string;
  tick: number;
  boardsAlive: number | null;
  actualTps: number | null;
  lastTickLatencyMs: number | null;
  frames: Frame[];
  decisions: Record<number, BoardDecision>;     // board_id → latest decision
  decisionTrail: { tick: number; boardId: number; move: Move; entry: BoardDecision }[];
  metrics: MetricsSummary | null;
  error: string;
  events: { kind: string; text: string; at: number }[];
}

export const emptyStream: StreamState = {
  connected: false,
  status: "",
  tick: 0,
  boardsAlive: null,
  actualTps: null,
  lastTickLatencyMs: null,
  frames: [],
  decisions: {},
  decisionTrail: [],
  metrics: null,
  error: "",
  events: [],
};

const MAX_TRAIL = 60;
const MAX_EVENTS = 40;

export function useSessionStream(sessionId: string | null): StreamState {
  const [state, setState] = useState<StreamState>(emptyStream);
  const ref = useRef<WebSocket | null>(null);

  useEffect(() => {
    if (!sessionId) {
      setState(emptyStream);
      return;
    }
    let closed = false;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let pingTimer: ReturnType<typeof setInterval> | null = null;

    const connect = () => {
      if (closed) return;
      const proto = location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${location.host}/api/v1/sessions/${sessionId}/stream`);
      ref.current = ws;

      ws.onopen = () => setState((s) => ({ ...s, connected: true, error: "" }));

      ws.onmessage = (ev) => {
        let msg: WsEvent;
        try {
          msg = JSON.parse(ev.data as string);
        } catch {
          return;
        }
        setState((s) => applyEvent(s, msg));
      };

      ws.onclose = () => {
        setState((s) => ({ ...s, connected: false }));
        if (pingTimer) clearInterval(pingTimer);
        if (!closed) {
          retryTimer = setTimeout(connect, 1500);
        }
      };
      ws.onerror = () => setState((s) => ({ ...s, connected: false, error: "connection error" }));

      // keepalive ping so the server's 30s receive-timeout doesn't drop us
      pingTimer = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) ws.send("ping");
      }, 10000);
    };

    connect();
    return () => {
      closed = true;
      if (retryTimer) clearTimeout(retryTimer);
      if (pingTimer) clearInterval(pingTimer);
      ref.current?.close();
    };
  }, [sessionId]);

  return state;
}

function applyEvent(s: StreamState, msg: WsEvent): StreamState {
  switch (msg.type) {
    case "snapshot":
      return {
        ...s,
        status: String((msg.state as Record<string, unknown>).status ?? ""),
        tick: Number((msg.state as Record<string, unknown>).tick ?? 0),
        boardsAlive: Number((msg.state as Record<string, unknown>).boards_alive ?? 0) || null,
        actualTps: Number((msg.state as Record<string, unknown>).actual_tps ?? 0) || null,
        frames: msg.frames,
        decisions: indexDecisions(msg.decisions),
        metrics: msg.metrics,
      };
    case "frames":
    case "keepalive": {
      // Coalesced update: latest frame set + per-board decisions win.
      const decisions = indexDecisions(msg.decisions);
      const trail = extendTrail(s.decisionTrail, msg.tick, decisions);
      return {
        ...s,
        status: msg.type === "keepalive" ? (msg as { status: string }).status : s.status,
        tick: msg.type === "frames" ? msg.tick : s.tick,
        boardsAlive: msg.type === "frames" ? msg.boards_alive : s.boardsAlive,
        actualTps: msg.type === "frames" && msg.actual_tps ? msg.actual_tps : s.actualTps,
        lastTickLatencyMs:
          msg.type === "frames" ? msg.last_tick_latency_ms : s.lastTickLatencyMs,
        frames: msg.frames,
        decisions,
        decisionTrail: trail,
      };
    }
    case "paused":
      return pushEvent({ ...s, status: "paused" }, "paused", `paused at tick ${msg.tick}`);
    case "resumed":
      return pushEvent({ ...s, status: "running" }, "resumed", `resumed at tick ${msg.tick}`);
    case "speed_changed":
      return pushEvent(s, "speed", `speed → ${msg.tps.toFixed(1)} ticks/s`);
    case "abstention_changed":
      return pushEvent(
        s,
        "abstention",
        `abstention threshold → ${msg.threshold.toFixed(2)}`,
      );
    case "tick_overrun":
      return pushEvent(
        s,
        "overrun",
        `tick ${msg.tick} overran: ${msg.latency_ms.toFixed(0)}ms > ${msg.budget_ms.toFixed(0)}ms budget — clock slowed`,
      );
    case "decision_discarded":
      return pushEvent(
        s,
        "failed",
        `decision discarded at tick ${msg.tick}: ${msg.reason}`,
      );
    case "teacher_fallback":
      return pushEvent(s, "fallback", `teacher fallback at tick ${msg.tick}: ${msg.reason}`);
    case "inference_failure":
      return pushEvent(
        { ...s, status: "paused" },
        "inference-failure",
        `inference failed at tick ${msg.tick} — ${msg.action}`,
      );
    case "session_failed":
      return pushEvent({ ...s, status: "failed" }, "failed", msg.error);
    case "finished":
      return pushEvent({ ...s, status: msg.status }, "finished", `session ${msg.status} — ${msg.episodes} episodes`);
    default:
      return s;
  }
}

function indexDecisions(list: BoardDecision[] | undefined): Record<number, BoardDecision> {
  const out: Record<number, BoardDecision> = {};
  if (!list) return out;
  for (const d of list) out[d.board_id] = d;
  return out;
}

function extendTrail(
  trail: StreamState["decisionTrail"],
  tick: number,
  decisions: Record<number, BoardDecision>,
): StreamState["decisionTrail"] {
  const entries = Object.values(decisions);
  if (!entries.length) return trail;
  const next = [
    ...trail,
    ...entries.map((entry) => ({ tick, boardId: entry.board_id, move: entry.applied_move, entry })),
  ];
  return next.slice(-MAX_TRAIL);
}

function pushEvent(s: StreamState, kind: string, text: string): StreamState {
  return {
    ...s,
    events: [...s.events, { kind, text, at: Date.now() }].slice(-MAX_EVENTS),
  };
}
