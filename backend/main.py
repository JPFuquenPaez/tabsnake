"""uvicorn entry: `uv run python -m backend.main` (port via SNAKE_PORT)."""
from __future__ import annotations

import faulthandler
import signal

import uvicorn

from .config import get_settings

# SIGUSR1 → dump all thread stacks (debugging aid for wedged inference).
faulthandler.register(signal.SIGUSR1, all_threads=True)

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "backend.app:app",
        host="0.0.0.0",
        port=settings.port,
        reload=False,
        log_level="info",
        ws_ping_interval=20,
        ws_ping_timeout=20,
    )
