// Move-probability bars (focus view, design §4.10).
// IMPORTANT semantics: these estimate the TEACHER'S action label — never
// survival or apple-eating probability (design §1.2). Labeled accordingly.

import type { Move } from "./types";
import { MOVES } from "./types";

const MOVE_COLORS: Record<Move, string> = {
  up: "#38bdf8",
  down: "#a78bfa",
  left: "#fbbf24",
  right: "#f472b6",
};

const MOVE_ARROWS: Record<Move, string> = { up: "↑", down: "↓", left: "←", right: "→" };

export function ProbBars({
  decision,
}: {
  /** Structural subset — accepts live BoardDecision and stored TickDecision. */
  decision: {
    raw_probabilities: Record<Move, number>;
    masked_probabilities: Record<Move, number>;
  };
}) {
  const total = MOVES.reduce((acc, m) => acc + (decision.raw_probabilities[m] ?? 0), 0) || 1;
  const maskedTotal =
    MOVES.reduce((acc, m) => acc + (decision.masked_probabilities[m] ?? 0), 0) || 1;

  return (
    <div className="probbars">
      <div className="probbars-title">
        P(teacher move) — label estimates, not survival odds
      </div>
      {MOVES.map((m) => {
        const raw = (decision.raw_probabilities[m] ?? 0) / total;
        const masked = (decision.masked_probabilities[m] ?? 0) / maskedTotal;
        return (
          <div key={m} className="probbar-row">
            <span className="probbar-label">
              {MOVE_ARROWS[m]} {m}
            </span>
            <div className="probbar-track">
              <div
                className="probbar-raw"
                style={{ width: `${raw * 100}%`, background: MOVE_COLORS[m] }}
              />
              <div
                className="probbar-masked"
                style={{
                  width: `${masked * 100}%`,
                  background: "repeating-linear-gradient(90deg, rgba(255,255,255,0.35) 0 2px, transparent 2px 4px)",
                }}
              />
            </div>
            <span className="probbar-num">
              {(masked * 100).toFixed(1)}%
            </span>
          </div>
        );
      })}
      <div className="probbars-legend">
        solid = raw · hatched = after safety mask · moves zeroed by the mask show as 0%
      </div>
    </div>
  );
}
