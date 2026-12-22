"""Session lifecycle: create, list, read, update, reset, delete.

``SessionManager`` is the only writer of session rows. Every operation is keyed
by ``(session_id, owner_id)``: an owner can never see, reset or delete a session
they do not own, and a foreign id is indistinguishable from a missing one.
"""

from __future__ import annotations

import secrets
from typing import Any

from mie.config.settings import Settings
from mie.context.schemas import (
    MAX_SYSTEM_INSTRUCTIONS,
    STRATEGIES,
    Session,
    validate_owner_id,
)
from mie.context.store import SessionStore, SQLiteSessionStore
from mie.core.exceptions import SessionNotFoundError

SESSION_ID_PREFIX = "ses_"
SESSION_ID_BYTES = 16


def new_session_id() -> str:
    return f"{SESSION_ID_PREFIX}{secrets.token_hex(SESSION_ID_BYTES)}"


class SessionManager:
    """Creates and owns conversation sessions in the configured store."""

    def __init__(
        self,
        *,
        store: SessionStore | None = None,
        settings: Settings | None = None,
    ) -> None:
        if store is None:
            settings = settings or Settings()
            store = SQLiteSessionStore(settings.session_database_path)
        self.store = store
        self._settings = settings
        self.store.initialize()

    # ------------------------------------------------------------------ create
    def create_session(
        self,
        owner_id: str,
        *,
        title: str | None = None,
        system_instructions: str | None = None,
        strategy: str | None = None,
        max_context_tokens: int | None = None,
        reserved_output_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Session:
        owner = validate_owner_id(owner_id)
        if strategy is not None and strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        session = Session(
            session_id=new_session_id(),
            owner_id=owner,
            title=title,
            system_instructions=system_instructions,
            strategy=strategy or self._default_strategy(),
            max_context_tokens=max_context_tokens,
            reserved_output_tokens=reserved_output_tokens,
            metadata=metadata or {},
        )
        return self.store.create_session(session)

    def _default_strategy(self) -> str:
        settings = self._settings
        return settings.session_strategy if settings is not None else "summarise"

    # -------------------------------------------------------------------- read
    def get_session(self, session_id: str, owner_id: str) -> Session:
        owner = validate_owner_id(owner_id)
        session = self.store.get_session(session_id, owner)
        if session is None:
            raise SessionNotFoundError(
                "session not found for this owner",
                session_id=session_id,
                owner_id=owner,
            )
        return session

    def list_sessions(self, owner_id: str, *, limit: int = 50, offset: int = 0) -> list[Session]:
        return self.store.list_sessions(validate_owner_id(owner_id), limit=limit, offset=offset)

    # ------------------------------------------------------------------ update
    def update_session(self, session_id: str, owner_id: str, **fields: Any) -> Session:
        self.get_session(session_id, owner_id)
        if "system_instructions" in fields:
            instructions = fields["system_instructions"]
            if instructions is not None:
                if len(instructions) > MAX_SYSTEM_INSTRUCTIONS:
                    raise ValueError("system_instructions is too long")
                fields["system_instructions"] = instructions.strip() or None
        if "strategy" in fields and fields["strategy"] not in (None, *STRATEGIES):
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        updated = self.store.update_session(session_id, owner_id, **fields)
        if updated is None:
            raise SessionNotFoundError("session not found for this owner", session_id=session_id)
        return updated

    # ------------------------------------------------------------------ delete
    def delete_session(self, session_id: str, owner_id: str) -> None:
        if not self.store.delete_session(session_id, validate_owner_id(owner_id)):
            raise SessionNotFoundError("session not found for this owner", session_id=session_id)

    def reset_session(
        self,
        session_id: str,
        owner_id: str,
        *,
        keep_instructions: bool = True,
    ) -> Session:
        """Drop all messages (and the rolling summary); the session itself stays."""
        self.get_session(session_id, owner_id)
        fields: dict[str, Any] = {"summary": None, "summary_upto_id": 0}
        if not keep_instructions:
            fields["system_instructions"] = None
        reset = self.store.reset_session(session_id, validate_owner_id(owner_id), **fields)
        if reset is None:
            raise SessionNotFoundError("session not found for this owner", session_id=session_id)
        return reset
