"""Application settings (pydantic-settings, env-prefixed SNAKE_*)."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_prefix": "SNAKE_"}

    # Storage backend: "json" (default, no external services) | "postgres"
    storage: str = "json"
    # Postgres DSN when storage=postgres (postgres extra required)
    database_url: str | None = None
    # Data root for the JSON store + artifacts (contexts, replays, SHAP)
    data_dir: str = "data"
    # Port the API listens on (design §6; make configurable so the app can
    # run on 8001 if 8000 is taken by another process on the demo laptop)
    port: int = 8000
    # Session defaults
    default_boards: int = 36
    default_tps: float = 8.0
    max_boards: int = 36
    max_tps: float = 20.0
    min_tps: float = 0.5
    # Inference
    inference_timeout_s: float = 20.0
    # Frontend CORS (dev: Vite on :5173)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"


@lru_cache
def get_settings() -> Settings:
    return Settings()
