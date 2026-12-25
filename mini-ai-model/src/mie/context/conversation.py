"""Conversation turns: append messages, build context, record replies.

``ConversationManager`` owns the message flow. It stores user and assistant
messages, folds turns that leave the context window into a rolling summary, and
offers a preview (``build_context``), a blocking turn (``send``) and a streaming
turn (``stream``).

Text generation is injected as a plain callable so this layer never depends on
a particular runtime: ``engine_generator(engine)`` adapts the local inference
engine, tests pass fakes, and with no generator ``send``/``stream`` raise a
typed error instead of inventing an answer.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from typing import Any

from mie.config.settings import Settings
from mie.context.builder import ContextBuilder
from mie.context.schemas import (
    ChatChunk,
    ChatResult,
    ContextWindow,
    Message,
    Session,
)
from mie.context.session_manager import SessionManager
from mie.context.store import SessionStore, SQLiteSessionStore
from mie.context.tokens import TokenCounter, backend_token_counter
from mie.core.exceptions import ConversationGenerationError

TextGenerator = Callable[[str], Any]
TextStreamer = Callable[[str], Iterator[str]]


def engine_generator(engine: Any, options: Any = None, **generate_kwargs: Any) -> TextGenerator:
    """Adapt an ``InferenceEngine`` (or any object with ``generate``)."""
    if options is None:
        from mie.inference.types import GenerationOptions  # noqa: PLC0415

        options = GenerationOptions()

    def generate(prompt: str) -> Any:
        return engine.generate(prompt, options, **generate_kwargs)

    generate.engine = engine  # lets the conversation layer reuse the tokenizer
    return generate


def engine_streamer(engine: Any, options: Any = None, **stream_kwargs: Any) -> TextStreamer:
    """Adapt an ``InferenceEngine`` (or any object with ``stream``) to deltas."""
    if options is None:
        from mie.inference.types import GenerationOptions  # noqa: PLC0415

        options = GenerationOptions()

    def stream(prompt: str) -> Iterator[str]:
        for chunk in engine.stream(prompt, options, **stream_kwargs):
            delta = getattr(chunk, "delta", "")
            if delta:
                yield delta

    return stream


class ConversationManager:
    """Message history and context windows for sessions owned by one caller."""

    def __init__(
        self,
        *,
        sessions: SessionManager | None = None,
        store: SessionStore | None = None,
        settings: Settings | None = None,
        builder: ContextBuilder | None = None,
        generator: TextGenerator | None = None,
        streamer: TextStreamer | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        settings = settings or Settings()
        if sessions is None:
            store = store or SQLiteSessionStore(settings.session_database_path)
            sessions = SessionManager(store=store, settings=settings)
        self.sessions = sessions
        self.settings = settings
        self.builder = builder or ContextBuilder(token_counter=token_counter)
        self._generator = generator
        self._streamer = streamer
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- messages
    def add_user_message(self, session_id: str, owner_id: str, content: str) -> Message:
        session = self.sessions.get_session(session_id, owner_id)
        return self._store_message(session, Message.user(content))

    def add_assistant_message(
        self, session_id: str, owner_id: str, content: str, **metadata: Any
    ) -> Message:
        session = self.sessions.get_session(session_id, owner_id)
        return self._store_message(
            session, Message.assistant(content, metadata=dict(metadata or {}))
        )

    def _store_message(self, session: Session, message: Message) -> Message:
        self.refresh_token_counter()
        tokens = self.builder.counter.count(message.content)
        counted = message.model_copy(update={"session_id": session.session_id, "tokens": tokens})
        with self._lock:
            return self.sessions.store.add_message(counted, owner_id=session.owner_id)

    def history(self, session_id: str, owner_id: str, *, limit: int | None = None) -> list[Message]:
        self.sessions.get_session(session_id, owner_id)
        return self.sessions.store.list_messages(session_id, owner_id, limit=limit)

    # ----------------------------------------------------------------- context
    def build_context(
        self,
        session_id: str,
        owner_id: str,
        *,
        prompt: str | None = None,
        include_uncommitted: list[Message] | None = None,
        persist_summary: bool = True,
    ) -> ContextWindow:
        """One context window for this owner's session, summary folded in place.

        ``include_uncommitted`` lets a caller preview the window with messages
        that are not stored yet.
        """
        session = self.sessions.get_session(session_id, owner_id)
        with self._lock:
            history = self.sessions.store.list_messages(
                session_id, owner_id, after_id=session.summary_upto_id
            )
        history = [*history, *(include_uncommitted or [])]
        window = self.builder.build(
            history=history,
            prompt=prompt,
            system_instructions=session.system_instructions,
            summary=session.summary,
            session_id=session_id,
            max_context_tokens=session.max_context_tokens,
            reserved_output_tokens=session.reserved_output_tokens,
            strategy=session.strategy,
        )
        if persist_summary and window.truncated and window.summary not in (None, session.summary):
            self._persist_summary(session, window, history)
        return window

    def _persist_summary(
        self, session: Session, window: ContextWindow, history: list[Message]
    ) -> None:
        kept_ids = {message.id for message in window.messages if message.id is not None}
        folded_ids = [
            message.id
            for message in history
            if message.id is not None and message.id not in kept_ids
        ]
        if not folded_ids:
            return
        with self._lock:
            self.sessions.update_session(
                session.session_id,
                session.owner_id,
                summary=window.summary,
                summary_upto_id=max(folded_ids),
            )

    # -------------------------------------------------------------- generation
    def bind(self, generator: TextGenerator | None, streamer: TextStreamer | None = None) -> None:
        """Attach (or replace) the callables that produce assistant text."""
        self._generator = generator
        self._streamer = streamer

    def send(self, session_id: str, owner_id: str, prompt: str) -> ChatResult:
        """Build context with the prompt, generate one reply, store both turns."""
        self.sessions.get_session(session_id, owner_id)
        if self._generator is None:
            raise ConversationGenerationError("no text generator is configured for conversations")
        window = self.build_context(session_id, owner_id, prompt=prompt)
        text, stats = self._generate(window)
        return self._record(session_id, owner_id, prompt, text, stats, window)

    def _generate(self, window: ContextWindow) -> tuple[str, dict[str, Any]]:
        try:
            result = self._generator(window.prompt)
        except Exception as exc:  # noqa: BLE001 - surfaced as a typed MIE error
            if isinstance(exc, ConversationGenerationError):
                raise
            raise ConversationGenerationError(
                f"generation failed: {exc}", cause=type(exc).__name__
            ) from exc
        text = getattr(result, "text", None)
        if text is None or not str(text).strip():
            raise ConversationGenerationError("the generator returned no text")
        stats: dict[str, Any] = {}
        for name in ("model_id", "finish_reason", "device"):
            value = getattr(result, name, None)
            if value is not None:
                stats[name] = getattr(value, "value", value)
        metrics = getattr(result, "stats", None)
        if metrics is not None and hasattr(metrics, "model_dump"):
            stats["tokens"] = metrics.model_dump()
        return str(text), stats

    def _record(
        self,
        session_id: str,
        owner_id: str,
        prompt: str,
        text: str,
        stats: dict[str, Any],
        window: ContextWindow,
    ) -> ChatResult:
        self.refresh_token_counter()
        messages = [
            Message.user(prompt, tokens=self.builder.counter.count(prompt)),
            Message.assistant(
                text, tokens=self.builder.counter.count(text), metadata={"generation": stats}
            ),
        ]
        saved = self.sessions.store.add_messages(
            [message.model_copy(update={"session_id": session_id}) for message in messages],
            owner_id=owner_id,
        )
        reply = saved[1]
        return ChatResult(session_id=session_id, reply=reply, context=window)

    # ----------------------------------------------------------------- stream
    def stream(self, session_id: str, owner_id: str, prompt: str) -> Iterator[ChatChunk]:
        """Yield deltas, then a final chunk carrying the stored reply.

        Without a streamer the generator is called once and its whole reply is
        yielded as a single delta; the result is identical either way.
        """
        self.sessions.get_session(session_id, owner_id)
        if self._generator is None and self._streamer is None:
            raise ConversationGenerationError("no text generator is configured for conversations")
        self.refresh_token_counter()
        window = self.build_context(session_id, owner_id, prompt=prompt)
        parts: list[str] = []
        stats: dict[str, Any] = {}
        if self._streamer is not None:
            for delta in self._streamer(window.prompt):
                if not delta:
                    continue
                parts.append(delta)
                yield ChatChunk(delta=delta)
        else:
            text, stats = self._generate(window)
            parts.append(text)
            yield ChatChunk(delta=text)
        text = "".join(parts)
        if not text.strip():
            raise ConversationGenerationError("the generator returned no text")
        result = self._record(session_id, owner_id, prompt, text, stats, window)
        yield ChatChunk(done=True, result=result)

    # ------------------------------------------------------------------ tokens
    def use_backend_counter(self, backend: object) -> None:
        """Swap in the inference backend's real tokenizer when one is loaded."""
        self.builder.counter = backend_token_counter(backend)

    def refresh_token_counter(self) -> None:
        """Use the loaded model's tokenizer for budgets, when it has one."""
        engine = getattr(self._generator, "engine", None)
        backend = getattr(engine, "backend", None)
        if backend is None or not callable(getattr(backend, "count_tokens", None)):
            return
        is_loaded = getattr(backend, "is_loaded", None)
        if callable(is_loaded) and not is_loaded():
            return
        self.use_backend_counter(backend)

    # ------------------------------------------------------------------ reset
    def reset(self, session_id: str, owner_id: str, *, keep_instructions: bool = True) -> Session:
        return self.sessions.reset_session(
            session_id, owner_id, keep_instructions=keep_instructions
        )
