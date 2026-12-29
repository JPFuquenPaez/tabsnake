"""System-level metrics (design §4.8 system-level + §7 observability).

Full tick-path latency (encode + infer + mask + simulate + serialize):
p50/p95/p99, batch size, SLO violations, fallback counts, mask-intervention
counts, inference-seconds (cost). Ring buffers bound memory; the API exposes
per-session and global views. A Prometheus-format /metrics text is provided.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Deque
from collections import deque


@dataclass
class TickPhaseTiming:
    """Latency breakdown per tick (design §4.8: measured end-to-end)."""

    encode_ms: float = 0.0
    infer_ms: float = 0.0
    mask_ms: float = 0.0
    simulate_ms: float = 0.0
    serialize_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (self.encode_ms + self.infer_ms + self.mask_ms
                + self.simulate_ms + self.serialize_ms)


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, math.ceil(pct / 100 * len(s)) - 1))
    return s[k]


@dataclass
class RingBuffer:
    """Bounded metric buffer — the app runs long sessions by design."""

    maxlen: int = 10_000
    _items: Deque[float] = field(default_factory=lambda: deque(maxlen=10_000))

    def push(self, v: float) -> None:
        self._items.append(v)

    def snapshot(self) -> list[float]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)


class MetricsRegistry:
    """Per-session + global system metrics.

    SLO: the tick budget (1000 / ticks_per_second ms). A tick that exceeds it
    counts as a violation; the orchestrator SLOWS THE CLOCK (never skips
    transitions, never bursts catch-up — design §4.5/§4.7).
    """

    def __init__(self, tick_budget_ms: float | None = None):
        self.tick_budget_ms = tick_budget_ms  # None → no SLO tracking
        self.tick_totals: RingBuffer = RingBuffer()
        self.tick_phases: dict[str, RingBuffer] = {
            "encode": RingBuffer(), "infer": RingBuffer(),
            "mask": RingBuffer(), "simulate": RingBuffer(), "serialize": RingBuffer(),
        }
        self.batch_sizes: RingBuffer = RingBuffer()
        self.slo_violations = 0
        self.ticks_total = 0
        self.fallback_count = 0          # teacher fallbacks (timeout/abstention)
        self.mask_intervention_count = 0
        self.zero_mass_events = 0
        self.inference_seconds_total = 0.0  # cost: GPU/inference time (design §7)
        self.started_at = time.time()

    # -- recording -------------------------------------------------------------
    def record_tick(
        self,
        timing: TickPhaseTiming,
        batch_size: int,
        *,
        fallback: bool = False,
        mask_interventions: int = 0,
        zero_mass: bool = False,
        infer_seconds: float = 0.0,
    ) -> bool:
        """Record one tick. Returns True when it violated the tick budget."""
        self.ticks_total += 1
        total = timing.total_ms
        self.tick_totals.push(total)
        self.tick_phases["encode"].push(timing.encode_ms)
        self.tick_phases["infer"].push(timing.infer_ms)
        self.tick_phases["mask"].push(timing.mask_ms)
        self.tick_phases["simulate"].push(timing.simulate_ms)
        self.tick_phases["serialize"].push(timing.serialize_ms)
        self.batch_sizes.push(batch_size)
        if fallback:
            self.fallback_count += 1
        self.mask_intervention_count += mask_interventions
        if zero_mass:
            self.zero_mass_events += 1
        self.inference_seconds_total += infer_seconds
        violated = self.tick_budget_ms is not None and total > self.tick_budget_ms
        if violated:
            self.slo_violations += 1
        return violated

    # -- reporting --------------------------------------------------------------
    def summary(self) -> dict:
        totals = self.tick_totals.snapshot()
        phases = {
            name: {
                "p50": percentile(buf.snapshot(), 50),
                "p95": percentile(buf.snapshot(), 95),
                "p99": percentile(buf.snapshot(), 99),
            }
            for name, buf in self.tick_phases.items()
        }
        return {
            "ticks_total": self.ticks_total,
            "tick_latency_ms": {
                "p50": percentile(totals, 50),
                "p95": percentile(totals, 95),
                "p99": percentile(totals, 99),
                "max": max(totals) if totals else None,
            },
            "tick_phases_ms": phases,
            "batch_size_avg": (sum(self.batch_sizes.snapshot()) / len(self.batch_sizes))
            if len(self.batch_sizes) else None,
            "slo": {
                "tick_budget_ms": self.tick_budget_ms,
                "violations": self.slo_violations,
                "violation_rate": (
                    self.slo_violations / self.ticks_total if self.ticks_total else None
                ),
            },
            "counters": {
                "fallbacks": self.fallback_count,
                "mask_interventions": self.mask_intervention_count,
                "zero_mass_events": self.zero_mass_events,
                "inference_seconds_total": round(self.inference_seconds_total, 3),
            },
            "uptime_seconds": round(time.time() - self.started_at, 1),
        }

    def prometheus(self) -> str:
        """Prometheus text format for /metrics (design §8 monitoring)."""
        s = self.summary()
        lines = [
            "# HELP snake_ticks_total Total ticks recorded.",
            "# TYPE snake_ticks_total counter",
            f"snake_ticks_total {self.ticks_total}",
            "# HELP snake_tick_latency_ms Tick-path latency histogram points.",
            "# TYPE snake_tick_latency_ms gauge",
        ]
        for k, v in s["tick_latency_ms"].items():
            if v is not None:
                lines.append(f"snake_tick_latency_ms{{quantile=\"{k}\"}} {v}")
        for phase, pts in s["tick_phases_ms"].items():
            for q, v in pts.items():
                if v is not None:
                    lines.append(f"snake_tick_phase_ms{{phase=\"{phase}\",quantile=\"{q}\"}} {v}")
        lines += [
            "# HELP snake_slo_violations Ticks exceeding the tick budget.",
            "# TYPE snake_slo_violations counter",
            f"snake_slo_violations {self.slo_violations}",
            "# HELP snake_fallback_count Teacher fallback events.",
            "# TYPE snake_fallback_count counter",
            f"snake_fallback_count {self.fallback_count}",
            "# HELP snake_mask_interventions Mask interventions (assistance).",
            "# TYPE snake_mask_interventions counter",
            f"snake_mask_interventions {self.mask_intervention_count}",
            "# HELP snake_inference_seconds_total Inference compute seconds.",
            "# TYPE snake_inference_seconds_total counter",
            f"snake_inference_seconds_total {self.inference_seconds_total:.3f}",
        ]
        return "\n".join(lines) + "\n"
