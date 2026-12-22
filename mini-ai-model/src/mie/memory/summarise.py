"""Extractive memory summarisation.

Summaries are built only from text that is already stored: sentence selection
picks verbatim sentences (or a word-boundary prefix when one sentence is longer
than the budget). Nothing is paraphrased or invented, so a summary can never
claim a fact that was not in the source memories.
"""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter

from mie.core.exceptions import MemoryDisabledError
from mie.memory.retriever import tokenize
from mie.memory.schemas import (
    CATEGORIES,
    MemoryRecord,
    SessionSummaryResult,
    compute_expires_at,
    ensure_utc,
    utc_now,
    validate_memory_content,
    validate_owner_id,
    validate_session_id,
)
from mie.memory.store import MemoryStore

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _truncate(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return text[:max_chars]
    cut = text[: max_chars - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    if not cut:
        cut = text[: max_chars - 1]
    return cut.rstrip() + "…"


class MemorySummarizer:
    """Deterministic, extractive summariser for text, memory sets and sessions."""

    def __init__(self, store: MemoryStore, *, clock=None) -> None:
        self.store = store
        self.clock = clock or utc_now

    # ------------------------------------------------------------------ text
    def summarise_text(self, text: str, *, max_chars: int = 500) -> str:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        source = text.strip()
        if not source:
            return ""
        if len(source) <= max_chars:
            return source

        sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(source) if part.strip()]
        if len(sentences) <= 1:
            return _truncate(source, max_chars)

        frequencies: Counter[str] = Counter()
        sentence_tokens: list[list[str]] = []
        for sentence in sentences:
            tokens = tokenize(sentence) or tokenize(sentence, drop_stopwords=False)
            sentence_tokens.append(tokens)
            frequencies.update(tokens)

        scores = []
        for index, tokens in enumerate(sentence_tokens):
            if not tokens:
                score = 0.0
            else:
                score = sum(frequencies[token] for token in tokens) / math.sqrt(len(tokens))
            scores.append((score, -index, index))
        scores.sort(reverse=True)

        chosen: list[int] = []
        used = 0
        for _, _, index in scores:
            sentence = sentences[index]
            cost = len(sentence) + (1 if chosen else 0)
            if used + cost <= max_chars:
                chosen.append(index)
                used += cost
        if not chosen:
            return _truncate(sentences[scores[0][2]], max_chars)
        chosen.sort()
        joined = " ".join(sentences[index] for index in chosen)
        return _truncate(joined, max_chars) if len(joined) > max_chars else joined

    # ------------------------------------------------------------------ memories
    def summarise_memories(self, memories: list[MemoryRecord], *, max_chars: int = 1000) -> str:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if not memories:
            return ""
        ordered = sorted(memories, key=lambda record: (record.created_at, record.id))
        lines = [f"[{record.category}] {record.content.strip()}" for record in ordered]
        joined = "\n".join(lines)
        if len(joined) <= max_chars:
            return joined

        picked: list[str] = []
        used = 0
        for line in lines:
            separator = 1 if picked else 0
            remaining = max_chars - used - separator
            if remaining <= 0:
                break
            if len(line) <= remaining:
                picked.append(line)
                used += separator + len(line)
            elif not picked:
                picked.append(_truncate(line, max_chars))
                used = len(picked[0])
                break
            else:
                break
        return "\n".join(picked)[:max_chars]

    # ------------------------------------------------------------------ sessions
    def summarise_session(
        self,
        owner_id: str,
        session_id: str,
        *,
        max_chars: int = 1000,
        persist: bool = True,
        forget_sources: bool = False,
        categories: list[str] | None = None,
    ) -> SessionSummaryResult:
        owner = validate_owner_id(owner_id)
        session = validate_session_id(session_id)
        if session is None:
            raise ValueError("session_id is required to summarise a session")
        if forget_sources and not persist:
            raise ValueError("forget_sources requires persist=True, otherwise the data is lost")
        if categories is not None:
            unknown = [c for c in categories if c not in CATEGORIES]
            if unknown:
                raise ValueError(f"category must be one of {CATEGORIES}")
        settings = self.store.get_settings(owner)
        now = ensure_utc(self.clock())
        empty = SessionSummaryResult(
            owner_id=owner, session_id=session, summary=None, summary_text="", sources_count=0
        )
        if not settings.enabled:
            raise MemoryDisabledError("Memory is disabled for this owner", owner_id=owner)
        if persist and "summary" in settings.disabled_categories:
            raise MemoryDisabledError(
                "Summary memories are disabled for this owner",
                owner_id=owner,
                category="summary",
            )
        if persist and not settings.summarise_sessions:
            raise MemoryDisabledError(
                "Session summarisation is disabled for this owner", owner_id=owner
            )

        requested = (
            list(categories)
            if categories is not None
            else [c for c in CATEGORIES if c != "summary"]
        )
        visible = {c for c in requested if c != "summary" and c not in settings.disabled_categories}
        sources = [
            record
            for record in self.store.list_memories(owner, include_expired=False, now=now)
            if record.session_id == session and record.category in visible
        ]
        if not sources:
            return empty

        summary_text = self.summarise_memories(sources, max_chars=max_chars)
        if not summary_text.strip():
            return empty

        summary_record: MemoryRecord | None = None
        if persist:
            self.store.delete_expired(owner, now=now)
            summary_record = MemoryRecord(
                id=f"mem_{uuid.uuid4().hex}",
                owner_id=owner,
                session_id=session,
                category="summary",
                content=validate_memory_content(summary_text),
                importance=0.7,
                source="system",
                tags=["session-summary"],
                metadata={
                    "source_memory_ids": [record.id for record in sources],
                    "sources_count": len(sources),
                },
                pinned=False,
                created_at=now,
                updated_at=now,
                expires_at=compute_expires_at(settings, "summary", created_at=now),
            )
            self.store.create(summary_record, max_memories=settings.max_memories)

        forgotten = 0
        if forget_sources:
            forgotten = self.store.delete_matching(
                owner,
                ids=[record.id for record in sources],
                session_id=session,
                now=now,
            )
        return SessionSummaryResult(
            owner_id=owner,
            session_id=session,
            summary=summary_record,
            summary_text=summary_text,
            source_ids=[record.id for record in sources],
            sources_count=len(sources),
            forgotten_sources=forgotten,
        )
