"""WebSocket fanout regression tests — coalescing, ordering, isolation.

Drives the app's broadcast/mailbox internals directly with fake sockets:
the fake's send can be gated, so 'client is lagging' is deterministic.
The old fanout sent to every client SEQUENTIALLY in one task with a 5s
timeout each — one stuck client stalled the whole session's event stream,
and 'frames may be coalesced' was a comment, not behavior.
"""
from __future__ import annotations

import asyncio
import contextlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend import app as app_module  # noqa: E402


class FakeWS:
    """send_json records the event; optionally blocks on a gate first."""

    def __init__(self):
        self.sent: list[dict] = []
        self.attempts = 0
        self.gate: asyncio.Event | None = None
        self.fail = False

    def block_next_send(self) -> asyncio.Event:
        self.gate = asyncio.Event()
        return self.gate

    async def send_json(self, event):
        self.attempts += 1
        if self.fail:
            raise RuntimeError("socket is dead")
        if self.gate is not None:
            await self.gate.wait()
        self.sent.append(event)


async def _until(cond):
    """Yield to the loop until cond() is true (bounded)."""
    for _ in range(500):
        if cond():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition never reached")


@pytest.fixture(autouse=True)
async def _clean_clients():
    app_module._ws_clients.clear()
    yield
    for sid in list(app_module._ws_clients):
        for client in list(app_module._ws_clients[sid]):
            app_module._ws_unregister(sid, client)
    app_module._ws_clients.clear()
    # let cancelled writers finish so nothing leaks across tests
    for task in asyncio.all_tasks():
        if task is not asyncio.current_task() and not task.done():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(task, 1)


def _teardown(client):
    return client.task


class TestCoalescing:
    async def test_frames_coalesce_to_the_newest(self):
        ws = FakeWS()
        gate = ws.block_next_send()
        client = app_module._ws_register("s1", ws)
        app_module._broadcast_event("s1", {"type": "frames", "tick": 1})
        await _until(lambda: ws.attempts == 1)  # writer is parked sending tick 1
        # while it lags: two more frames and an ordered event arrive
        app_module._broadcast_event("s1", {"type": "frames", "tick": 2})
        app_module._broadcast_event("s1", {"type": "paused", "tick": 2})
        app_module._broadcast_event("s1", {"type": "frames", "tick": 3})
        gate.set()
        await asyncio.wait_for(client.idle.wait(), 2)

        assert [e["type"] for e in ws.sent] == ["frames", "paused", "frames"]
        # tick 2 was coalesced away by tick 3 — only the newest frame lands
        assert [e["tick"] for e in ws.sent if e["type"] == "frames"] == [1, 3]
        assert client.latest_frame is None and not client.ordered

    async def test_non_frame_events_are_never_dropped_or_reordered(self):
        ws = FakeWS()
        gate = ws.block_next_send()
        client = app_module._ws_register("s1", ws)
        app_module._broadcast_event("s1", {"type": "frames", "tick": 1})
        await _until(lambda: ws.attempts == 1)
        for ev in (
            {"type": "paused"}, {"type": "tick_overrun"}, {"type": "resumed"},
            {"type": "teacher_fallback"}, {"type": "finished"},
        ):
            app_module._broadcast_event("s1", ev)
        app_module._broadcast_event("s1", {"type": "frames", "tick": 9})
        gate.set()
        await asyncio.wait_for(client.idle.wait(), 2)

        assert [e["type"] for e in ws.sent] == [
            "frames", "paused", "tick_overrun", "resumed",
            "teacher_fallback", "finished", "frames",
        ]
        assert ws.sent[-1]["tick"] == 9

    async def test_dead_client_is_dropped_from_the_registry(self):
        ws = FakeWS()
        ws.fail = True
        client = app_module._ws_register("s1", ws)
        app_module._broadcast_event("s1", {"type": "frames", "tick": 1})
        await asyncio.wait_for(client.task, 2)  # the writer exits on send failure
        assert client.closed
        assert app_module._ws_clients.get("s1", []) == []
        assert ws.sent == []

    async def test_a_slow_client_never_blocks_a_fast_one(self):
        """Regression: the old fanout awaited every client sequentially —
        one stuck socket (up to the 5s timeout) stalled the whole session's
        stream. Each client now has its own writer."""
        slow, fast = FakeWS(), FakeWS()
        gate = slow.block_next_send()
        c_slow = app_module._ws_register("s1", slow)
        c_fast = app_module._ws_register("s1", fast)
        app_module._broadcast_event("s1", {"type": "frames", "tick": 1})
        await _until(lambda: slow.attempts == 1)  # slow is stuck mid-send

        await asyncio.wait_for(c_fast.idle.wait(), 2)  # fast already served
        assert [e["tick"] for e in fast.sent] == [1]
        assert slow.sent == []

        gate.set()
        await asyncio.wait_for(c_slow.idle.wait(), 2)
        assert [e["tick"] for e in slow.sent] == [1]

    async def test_broadcast_with_no_clients_is_a_noop(self):
        app_module._broadcast_event("s1", {"type": "frames", "tick": 1})  # must not raise
