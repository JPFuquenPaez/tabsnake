// Shared API + WebSocket types — mirror backend snake/engine.py frame(),
// orchestrator.py SessionState, metrics.py summary(), storage/models.py records.

export type Move = "up" | "down" | "left" | "right";
export const MOVES: Move[] = ["up", "down", "left", "right"];

export type SessionStatus = "running" | "paused" | "finished" | "failed" | "stopped";

/** One board's renderable state (engine.Board.frame()). */
export interface Frame {
  id: number;
  snake: [number, number][];       // head first
  apple: [number, number] | null;
  alive: boolean;
  outcome: string;                 // "" | dead | won | step_limit
  score: number;
  tick: number;
  dir: Move;
  length: number;
}

/** One board's decision at one tick (orchestrator → WS frames event). */
export interface BoardDecision {
  board_id: number;
  raw_probabilities: Record<Move, number>;
  masked_probabilities: Record<Move, number>;
  raw_move: Move;
  applied_move: Move;
  mask_intervened: boolean;
  fallback_used: boolean;
  abstained: boolean;
  teacher_move: Move | null;
  /** The exact encoded 35-feature row the model read this tick (demo aid). */
  features?: Record<string, number>;
}

/** Per-board decision trail entry (focus view tick history). */
export interface DecisionTrailEntry {
  tick: number;
  move: Move;
  raw: Record<Move, number>;
  masked: Record<Move, number>;
  mask_intervened: boolean;
  fallback_used: boolean;
  abstained: boolean;
}

/** WS event from /api/v1/sessions/{id}/stream. */
export type WsEvent =
  | { type: "snapshot"; state: Record<string, unknown>; frames: Frame[]; decisions: BoardDecision[]; metrics: MetricsSummary }
  | { type: "frames"; frames: Frame[]; decisions: BoardDecision[]; tick: number; boards_alive: number; last_tick_latency_ms: number | null; actual_tps: number }
  | { type: "keepalive"; tick: number; status: string; frames: Frame[]; decisions: BoardDecision[] }
  | { type: "paused" | "resumed"; tick: number }
  | { type: "speed_changed"; tps: number }
  | { type: "abstention_changed"; threshold: number }
  | { type: "tick_overrun"; tick: number; latency_ms: number; budget_ms: number }
  | { type: "decision_discarded"; tick: number; reason: string; echoed: Record<string, unknown>; expected: Record<string, unknown> }
  | { type: "teacher_fallback"; tick: number; reason: string }
  | { type: "inference_failure"; error: string; tick: number; action: string }
  | { type: "session_failed"; error: string }
  | { type: "finished"; status: string; episodes: number }
  | { type: "pong" }
  | { type: "error"; error: string };

export interface MetricsSummary {
  ticks_total: number;
  tick_latency_ms: { p50: number | null; p95: number | null; p99: number | null; max: number | null };
  tick_phases_ms: Record<string, { p50: number | null; p95: number | null; p99: number | null }>;
  batch_size_avg: number | null;
  slo: { tick_budget_ms: number; violations: number; violation_rate: number | null };
  counters: {
    fallbacks: number;
    mask_interventions: number;
    zero_mass_events: number;
    inference_seconds_total: number;
  };
  uptime_seconds: number;
}

/** A representation alias: distinct states collapsed onto one feature row — different teacher labels. */
export interface ContextAlias {
  feature_hash: string;
  moves: string[];
}

export interface ContextRecord {
  id: string;
  schema_version: string;
  strategy: string;
  n_examples: number;
  n_features: number;
  class_balance: Record<string, number>;
  storage_uri: string;
  built_at: string;
  warnings: string[];
  aliases: ContextAlias[];
  partitions: Record<string, number>;
  /** Rules the teacher labels were generated under; null/absent on legacy contexts. */
  rules_config?: {
    width: number;
    height: number;
    step_limit: number;
    wrap: boolean;
  } | null;
  holdout_size: number;
  calibration_size: number;
  metrics: Record<string, unknown>;
  tabicl_version: string;
  checkpoint: string;
  device: string;
}

export interface SessionRecord {
  id: string;
  context_id: string;
  policy: string;
  n_boards: number;
  ticks_per_second: number;
  rules_config: {
    width: number;
    height: number;
    step_limit: number;
    wrap: boolean;
  };
  seeds: Record<string, number>;
  checkpoint_version: string;
  schema_version: string;
  applied_actions: Record<string, string | null>[];
  started_at: string;
  status: SessionStatus;
  abstention_threshold: number;
  n_estimators: number;
  temperature: number;
  label: string;
  /** Only on live-session GETs (appended server-side). */
  live?: boolean;
  state?: {
    status: string;
    tick: number;
    boards_alive: number;
    n_boards: number;
    policy: string;
    tps: number;
    actual_tps: number;
    last_tick_latency_ms: number | null;
    error: string;
  };
  metrics?: MetricsSummary;
}

export interface EpisodeRecord {
  id: string;
  session_id: string;
  board_index: number;
  apples: number;
  survival_ticks: number;
  outcome: string;       // dead | won | step_limit | stopped
  reason: string;
  finished_at: string;
}

export interface LeaderboardRow {
  policy: string;
  mean_apples: number;
  mean_survival: number;
  outcomes: { apples: number; survival: number; dead: number; step_limit: number; won: number };
  apples_per_board?: number[];
  survival_per_board?: number[];
  n_boards: number;
  seed_suite: number;
  rules?: { width: number; height: number; wrap: boolean };
  context_id?: string;
  mask_interventions?: number;
  fallbacks?: number;
  note?: string;
}

export interface LeaderboardError {
  source: string;
  context?: string;
  policy?: string;
  error: string;
}

export interface CalibrationReport {
  context_id: string;
  target: string;
  accuracy_vs_teacher: number;
  reliability_curve: { bucket: string; mean_confidence: number; accuracy: number; n: number }[];
  ece: number;
  brier: number;
  log_loss: number;
  risk_coverage: { coverage: number; risk: number; threshold: number }[];
  n: number;
}

export interface MonitoringPayload {
  runtime: {
    tabicl_version: string;
    checkpoint: string;
    device: string;
    shap_available: boolean;
    n_contexts_warm?: number;
    [k: string]: unknown;
  };
  worker: Record<string, unknown>;
  sessions: Record<string, MetricsSummary>;
  global: MetricsSummary;
}

/** One board's stored decision at one tick (TICK_DECISION table; replay/explain payloads). */
export interface TickDecision {
  tick: number;
  board_id: number;
  raw_probabilities: Record<Move, number>;
  masked_probabilities: Record<Move, number>;
  raw_move: Move;
  applied_move: Move;
  mask_intervened: boolean;
  fallback_used: boolean;
  zero_mass: boolean;
  tick_latency_ms: number;
}

/** SHAP contributions for one tick (explain endpoint) — values are [row][feature][class]. */
export interface ShapExplanation {
  feature_names: string[];
  classes: string[];
  values: number[][][];
  base_values: number[][] | null;
}

export interface ExplainResponse {
  episode_id: string;
  tick: number;
  shap: ShapExplanation;
  decision: TickDecision;
}

export interface ReplayTick {
  tick: number;
  move: Move | null;
  frame: Frame;
  /** The deterministic teacher's move at this exact reconstructed state. */
  teacher_move: Move;
  /** The stored decision for this tick, when one was recorded. */
  decision?: TickDecision;
}

export interface ReplayResponse {
  episode_id: string;
  board_index: number;
  ticks: ReplayTick[];
  final: Frame;
  n_ticks: number;
}
