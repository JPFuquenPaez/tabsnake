"""TabICL Decision Service (design §4.5): async inference worker.

A synchronous predict_proba() inside the API event loop would block pause
commands, streaming, and other sessions. Inference therefore runs in a
dedicated async worker; the orchestrator never blocks on it.

Warm worker semantics:
- prepare_context() once per context version: builds the estimator, FITS the
  context (KV-cache projections built HERE, off the tick path), registers it.
- decide_batch(): ONE predict_proba call for ALL live boards in the tick.
  Labels derived from classes_ + argmax — single inference pass, no duplicate
  predict call. The ACTION ORDER from classes_ is persisted alongside the
  probabilities so downstream masks can never confuse array positions with
  moves.

Batch metadata and snapshot matching (design §4.5): every inference batch
carries session_id, episode/board ids, tick_id, context_version. Results are
echoed with batch_identity and applied ONLY to the matching state snapshot.
"""
from __future__ import annotations

import asyncio
import concurrent.futures

# Inference timeout (configurable via env) — design §4.5: on timeout,
# assisted modes fall back to the teacher (logged as a fallback event);
# pure-model mode pauses the session and records an inference failure.
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .inference import (
    PINNED_CLASSIFIER_CKPT,
    PINNED_TABICL_VERSION,
    mps_guard,
    resolve_device,
    runtime_info,
)
from .rules import MOVES

DEFAULT_INFERENCE_TIMEOUT_S = float(os.environ.get("SNAKE_INFERENCE_TIMEOUT_S", "20"))

# Dedicated single-thread executor for ALL estimator calls (fit, predict,
# SHAP). torch+MPS deadlocks when compute is dispatched from uvloop's libuv
# worker threads: Metal command buffers submitted off those threads can wedge
# inside MPSStream::synchronize → [MTLCommandBuffer waitUntilCompleted] and
# never complete (observed: first predict_proba of a session hangs forever
# while the same fit+predict succeeds from the process main thread). Keeping
# every estimator call on ONE long-lived thread matches the working path and
# also serializes GPU access by construction.
_MODEL_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="tabicl-compute"
)


async def run_model_call(fn, *args, timeout: float | None = None):
    """Run an estimator call on the dedicated model thread.

    MPS serialization is by construction (single thread); this replaces
    loop.run_in_executor(None, ...) for anything that touches the estimator.
    """
    loop = asyncio.get_running_loop()
    if timeout is not None:
        return await asyncio.wait_for(
            loop.run_in_executor(_MODEL_EXECUTOR, fn, *args), timeout=timeout
        )
    return await loop.run_in_executor(_MODEL_EXECUTOR, fn, *args)


class InferenceTimeout(RuntimeError):
    """decide_batch exceeded the configured timeout."""


class ModelUnavailable(RuntimeError):
    """TabICL is not installed / checkpoint unavailable."""


@dataclass
class BatchDecision:
    """One tick's inference result for all live boards."""

    moves: list[str]                   # argmax move per row (labels from classes_)
    probabilities: np.ndarray         # [n_rows, n_classes]
    action_order: list[str]           # classes_ — array-position → move mapping
    batch_identity: dict              # echoed for snapshot validation
    latency_ms: float
    fallback_used: bool = False       # teacher fallback ran (timeout, etc.)
    fallback_reason: str = ""


@dataclass
class _WarmEstimator:
    estimator: Any
    context_version: str
    class_names: list[str]
    built_at: float
    fit_seconds: float
    last_used: float = field(default_factory=time.time)


def warm_context_version(context_id: str, n_estimators: int, temperature: float) -> str:
    """Registry key for a warm estimator: context artifact × inference config.

    Different (n_estimators, temperature) pairs fit DIFFERENT estimators over
    the same context rows, so they must never share a registry slot: keying
    by context_id alone let a new session silently overwrite the KV cache
    live sessions were still using.
    """
    return f"{context_id}#ne{n_estimators}#t{temperature}"


def parse_warm_context_version(key: str) -> tuple[str, int, float]:
    """Inverse of warm_context_version: '<context_id>#ne<n>#t<t>' →
    (context_id, n_estimators, temperature). Context ids never contain '#'
    (uuid4/new_id strings), so splitting on the two suffix markers is exact."""
    try:
        ctx_id, ne_s, t_s = key.rsplit("#", 2)
        if not ne_s.startswith("ne") or not t_s.startswith("t"):
            raise ValueError
        return ctx_id, int(ne_s[2:]), float(t_s[1:])
    except ValueError:
        raise ValueError(f"malformed warm-context key: {key!r}") from None


class SnakeInferenceWorker:
    """Warm worker: prepare_context() once per context version, then serve
    batched predict calls against the retained estimator + KV cache.

    The KV cache is TabICL's fit-with-cache equivalent: the context's
    key/value projections are built during fit and reused by every predict
    call — the fast path the whole tick design depends on (design §4.5).
    """

    def __init__(self, inference_timeout_s: float = DEFAULT_INFERENCE_TIMEOUT_S):
        self.registry: dict[str, _WarmEstimator] = {}
        self.timeout_s = inference_timeout_s
        # Process-wide compute serialization on MPS (inference.py) plus this
        # worker-level lock: one prepare at a time, and prepare blocks
        # decide (bounded, short critical sections).
        self._lock = asyncio.Lock()

    # -- context preparation (off the tick path) ------------------------------
    async def prepare_context(
        self,
        X_context: np.ndarray,
        y_context: np.ndarray,
        context_version: str,
        *,
        n_estimators: int = 8,
        temperature: float = 0.9,
        seed: int = 42,
    ) -> str:
        """Fit the context once — KV cache built HERE, off the tick path.

        y arrives as integer class indices (context artifacts store ints);
        it is FIT with move-name labels so the estimator's classes_ ARE the
        four moves (design §1.2: typed by the application's class mapping —
        never trust raw estimator output to be move-typed). All downstream
        code reads action_order from classes_.
        """
        if not X_context.size:
            raise ValueError("empty context")
        runtime = runtime_info()
        if not runtime["tabicl_available"]:
            raise ModelUnavailable(
                "the `tabicl` package is not installed — install it to run model sessions"
            )
        y_names = np.asarray([MOVES[int(i)] for i in y_context])
        async with self._lock:
            loop = asyncio.get_running_loop()

            def _build() -> Any:
                from tabicl import TabICLClassifier

                est = TabICLClassifier(
                    n_estimators=n_estimators,
                    softmax_temperature=temperature,
                    kv_cache=True,
                    random_state=seed,
                    allow_auto_download=True,
                    checkpoint_version=PINNED_CLASSIFIER_CKPT,
                    # Pass the device EXPLICITLY: the constructor's internal
                    # auto-detect ignores SNAKE_DEVICE, and on this machine
                    # MPS kernel compiles can abort the process when macOS's
                    # Metal compiler service is unavailable. SNAKE_DEVICE=cpu
                    # must mean CPU end-to-end.
                    device=resolve_device(),
                )
                return est

            t0 = time.perf_counter()
            est = await run_model_call(_build)
            mps_guard(est)

            def _fit() -> Any:
                return est.fit(X_context, y_names)

            await run_model_call(_fit, timeout=self.timeout_s * 20)
            fit_s = time.perf_counter() - t0

            classes = [str(c) for c in getattr(est, "classes_", MOVES)]
            if set(classes) != set(MOVES):
                raise ModelUnavailable(
                    f"estimator classes_ {classes} != the four moves — "
                    "the context's class mapping is invalid"
                )
            self.registry[context_version] = _WarmEstimator(
                estimator=est,
                context_version=context_version,
                class_names=classes,
                built_at=time.time(),
                fit_seconds=fit_s,
            )
            return context_version

    # -- batched decision (the tick path) --------------------------------------
    async def decide_batch(self, batch: dict) -> BatchDecision:
        """One predict_proba call for ALL live boards in the tick.

        batch = {
            context_version, session_id, tick_id, board_ids, state_rows
        }
        Echoes batch_identity for snapshot validation (design §4.5).
        """
        context_version = batch["context_version"]
        warm = self.registry.get(context_version)
        if warm is None:
            raise ModelUnavailable(
                f"context version {context_version!r} is not prepared — "
                "prepare_context() first"
            )
        X = np.asarray(batch["state_rows"], dtype=np.float64)
        # Echo EXACTLY make_batch_identity's shape (session_id, generation,
        # pause_epoch, tick_id, board_ids). context_version routes the batch
        # to the right warm estimator here — it is NOT part of the snapshot
        # identity; including it would break the orchestrator's equality
        # check and silently discard every decision (the tick-0 busy loop).
        identity = make_batch_identity(
            batch.get("session_id"),
            batch.get("generation"),
            batch.get("pause_epoch"),
            batch.get("tick_id"),
            list(batch.get("board_ids", [])),
        )

        loop = asyncio.get_running_loop()

        def _predict() -> tuple[np.ndarray, list[str]]:
            proba = np.asarray(warm.estimator.predict_proba(X))
            action_order = [str(c) for c in warm.estimator.classes_]
            return proba, action_order

        t0 = time.perf_counter()
        try:
            proba, action_order = await run_model_call(_predict, timeout=self.timeout_s)
        except TimeoutError as exc:
            raise InferenceTimeout(
                f"decide_batch exceeded {self.timeout_s}s at tick {batch.get('tick_id')}"
            ) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Labels from classes_ + argmax — array positions never confused with moves.
        idx = np.asarray(proba).argmax(axis=1)
        moves = [action_order[i] for i in idx]
        return BatchDecision(
            moves=moves,
            probabilities=np.asarray(proba),
            action_order=action_order,
            batch_identity=identity,
            latency_ms=latency_ms,
        )

    # -- housekeeping ----------------------------------------------------------
    def drop_context(self, context_version: str) -> None:
        self.registry.pop(context_version, None)

    def status(self) -> dict:
        return {
            "prepared_contexts": len(self.registry),
            "device": resolve_device(),
            "tabicl_version": PINNED_TABICL_VERSION,
            "checkpoint": PINNED_CLASSIFIER_CKPT,
            "inference_timeout_s": self.timeout_s,
            "contexts": {
                v: {
                    "context_version": v,
                    "class_names": w.class_names,
                    "fit_seconds": round(w.fit_seconds, 3),
                    "built_at": w.built_at,
                }
                for v, w in self.registry.items()
            },
        }


def make_batch_identity(session_id: str, generation: int, pause_epoch: int,
                        tick: int, board_ids: list[int]) -> dict:
    """The batch identity echoed by the worker and validated by the
    orchestrator against the CAPTURED snapshot (design §4.5/§4.7)."""
    return {
        "session_id": session_id,
        "generation": generation,
        "pause_epoch": pause_epoch,
        "tick_id": tick,
        "board_ids": list(board_ids),
    }


def validate_batch_identity(echoed: dict, expected: dict) -> bool:
    """True when the echoed identity matches the captured snapshot exactly."""
    return echoed == expected
