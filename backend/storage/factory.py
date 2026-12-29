"""Repository factory: JSON (default) or Postgres, by config (design §5)."""
from __future__ import annotations

from backend.config import get_settings

from .jsonstore import ArtifactStore, JsonRepository
from .postgres import PostgresRepository


class StorageBundle:
    """The storage surface the app uses: repo + artifacts."""

    def __set_name__(self, owner, name):  # pragma: no cover
        pass

    def __init__(self, repo, artifacts: ArtifactStore, kind: str):
        self.repo = repo
        self.artifacts = artifacts
        self.kind = kind


def build_storage() -> StorageBundle:
    s = get_settings()
    if s.storage == "postgres":
        if not s.database_url:
            raise ValueError("SNAKE_STORAGE=postgres requires SNAKE_DATABASE_URL")
        repo = PostgresRepository(s.database_url)
        return StorageBundle(repo, ArtifactStore(), "postgres")
    repo = JsonRepository()
    return StorageBundle(repo, ArtifactStore(), "json")
