"""Structure-aware chunking with token-estimated size and overlap."""

from __future__ import annotations

import hashlib
import re

from mie.knowledge.cleaning import clean_text, is_meaningful
from mie.knowledge.schemas import ChunkDraft, ExtractedDocument, ExtractedSegment
from mie.knowledge.text import count_tokens, split_sentences

_WORD_RE = re.compile(r"\S+")


def _hard_split_words(text: str, max_chars: int) -> list[str]:
    """Split oversized text on word boundaries, falling back to raw characters."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for word in _WORD_RE.findall(text):
        if len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(word[i : i + max_chars] for i in range(0, len(word), max_chars))
            continue
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > max_chars:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _units_for_segment(segment: ExtractedSegment, max_chars: int) -> list[str]:
    """Break a segment into paragraphs/sentences/hard pieces no longer than max_chars."""
    text = clean_text(segment.text)
    if not text:
        return []
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            units.append(paragraph)
            continue
        for sentence in split_sentences(paragraph.replace("\n", " ")):
            if len(sentence) <= max_chars:
                units.append(sentence)
            else:
                units.extend(_hard_split_words(sentence, max_chars))
    return units


def _overlap_tail(text: str, overlap_chars: int, max_chars: int) -> str:
    if overlap_chars <= 0:
        return ""
    limit = min(overlap_chars, max(0, max_chars - 1))
    if limit <= 0 or len(text) <= limit:
        return ""
    tail = text[-limit:]
    space = tail.find(" ")
    if space != -1 and space < len(tail) - 1:
        tail = tail[space + 1 :]
    return tail.strip()


def _chunk_segment(
    segment: ExtractedSegment,
    *,
    body_budget: int,
    overlap_chars: int,
    header: str,
) -> list[str]:
    units = _units_for_segment(segment, body_budget)
    if not units:
        return []
    parts: list[str] = []
    fresh: list[str] = []
    fresh_len = 0
    overlap = ""

    def emit() -> None:
        nonlocal fresh, fresh_len, overlap
        if not fresh:
            return
        pieces = ([overlap] if overlap else []) + fresh
        body = "\n\n".join(pieces).strip()
        chunks = [header, body] if header else [body]
        full = "\n\n".join(part for part in chunks if part).strip()
        parts.append(full)
        overlap = _overlap_tail(body, overlap_chars, body_budget)
        fresh = []
        fresh_len = 0

    for unit in units:
        added = len(unit) + (2 if fresh else 0)
        overlap_prefix = len(overlap) + 2 if overlap else 0
        if fresh and overlap_prefix + fresh_len + added > body_budget:
            emit()
        if not fresh and overlap and len(overlap) + 2 + len(unit) > body_budget:
            overlap = ""
        fresh.append(unit)
        fresh_len += added
    emit()
    return parts


def chunk_document(
    document: ExtractedDocument,
    *,
    chunk_tokens: int = 300,
    overlap_tokens: int = 50,
) -> list[ChunkDraft]:
    """Chunk an extracted document while preserving page/section/row locators."""
    if chunk_tokens < 32:
        raise ValueError("chunk_tokens must be at least 32")
    if overlap_tokens < 0 or overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be >= 0 and less than chunk_tokens")

    chunk_chars = chunk_tokens * 4
    overlap_chars = overlap_tokens * 4
    drafts: list[ChunkDraft] = []

    for segment in document.segments:
        heading = clean_text(segment.heading or "").split("\n", 1)[0].strip()
        if heading and len(heading) > max(0, min(80, chunk_chars // 4)):
            heading = heading[: max(1, min(80, chunk_chars // 4))].rstrip()
        header = heading if heading else ""
        prefix_len = len(header) + 2 if header else 0
        body_budget = max(chunk_chars - prefix_len, chunk_chars // 2)
        if prefix_len and body_budget + prefix_len > chunk_chars:
            header = ""
            prefix_len = 0
            body_budget = chunk_chars
        texts = _chunk_segment(
            segment, body_budget=body_budget, overlap_chars=overlap_chars, header=header
        )
        for part_number, text in enumerate(texts, start=1):
            cleaned = clean_text(text)
            if not is_meaningful(cleaned):
                continue
            locator = segment.locator
            if len(texts) > 1:
                locator = f"{segment.locator}, part {part_number}"
            drafts.append(
                ChunkDraft(
                    chunk_index=len(drafts),
                    text=cleaned,
                    token_count=count_tokens(cleaned),
                    char_count=len(cleaned),
                    locator=locator,
                    heading=heading or None,
                    content_hash=hashlib.sha256(cleaned.encode("utf-8")).hexdigest(),
                )
            )
    return drafts
