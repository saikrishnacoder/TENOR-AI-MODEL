"""Shared fixtures for memory tests: real SQLite in a temp directory + a fake clock."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mie.memory import MemoryManager, SQLiteMemoryStore


class FakeClock:
    """Deterministic UTC clock for expiration and recency tests."""

    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 1, 10, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, *, hours: float = 0.0, days: float = 0.0) -> datetime:
        self.now = self.now + timedelta(hours=hours, days=days)
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def mem_store(tmp_path: Path) -> SQLiteMemoryStore:
    return SQLiteMemoryStore(tmp_path / "memory.db")


@pytest.fixture
def manager(mem_store: SQLiteMemoryStore, clock: FakeClock) -> MemoryManager:
    return MemoryManager(mem_store, clock=clock)
