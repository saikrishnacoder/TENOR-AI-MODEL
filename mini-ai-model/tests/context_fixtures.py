"""Shared fixtures for the context tests: real SQLite in a temp directory."""

from __future__ import annotations

from pathlib import Path

import pytest

from mie.config.settings import Settings
from mie.context.budget import TokenBudgetManager
from mie.context.builder import ContextBuilder
from mie.context.conversation import ConversationManager
from mie.context.session_manager import SessionManager
from mie.context.store import SessionStore, SQLiteSessionStore


class FakeResult:
    """Shape-compatible with ``GenerationResponse`` for the manager."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.model_id = "fake-model"
        self.finish_reason = "stop"
        self.device = "cpu"

        class Stats:
            prompt_tokens = 1
            completion_tokens = 2

        self.stats = Stats()


class FakeEngine:
    """Minimal inference engine stand-in: echoes and counts calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.fail_with: Exception | None = None

    def generate(self, prompt: str, options=None, **kwargs):
        self.calls.append(prompt)
        if self.fail_with is not None:
            raise self.fail_with
        return FakeResult(f"echo:{len(self.calls)}:{prompt.splitlines()[-2][-12:]}")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        environment="test",
        allowed_hosts=["testserver", "127.0.0.1", "localhost"],
    )


@pytest.fixture
def store(settings: Settings) -> SQLiteSessionStore:
    return SQLiteSessionStore(settings.session_database_path)


@pytest.fixture
def sessions(store: SessionStore) -> SessionManager:
    return SessionManager(store=store)


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def conversations(sessions: SessionManager, engine: FakeEngine) -> ConversationManager:
    from mie.context.conversation import engine_generator

    return ConversationManager(
        sessions=sessions,
        generator=engine_generator(engine),
    )


@pytest.fixture
def builder() -> ContextBuilder:
    return ContextBuilder(
        budget=TokenBudgetManager(max_context_tokens=512, reserved_output_tokens=64)
    )
