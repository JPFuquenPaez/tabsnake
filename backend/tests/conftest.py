"""Shared pytest fixtures."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure the repo root is importable when tests run from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.snake.rules import RulesConfig  # noqa: E402


@pytest.fixture
def rules() -> RulesConfig:
    return RulesConfig()


@pytest.fixture
def small_rules() -> RulesConfig:
    """5x5 grid, step_limit small for quick terminal tests."""
    return RulesConfig(width=5, height=5, start_length=3, start_head=(2, 2), step_limit=60)
