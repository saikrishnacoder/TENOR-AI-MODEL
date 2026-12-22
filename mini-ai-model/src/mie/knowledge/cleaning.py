"""Document cleaning: normalise extracted text without changing its meaning."""

from __future__ import annotations

import re
import unicodedata

_KEEP_CONTROLS = {"\n", "\t"}
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_SPACE_RUN_RE = re.compile(r"[ \t]+")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_UNDERSCORE_BOLD_RE = re.compile(r"(?<!\w)__(.+?)__(?!\w)")
_STRIKE_RE = re.compile(r"~~(.+?)~~")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")


def _strip_controls(text: str) -> str:
    return "".join(ch for ch in text if ch in _KEEP_CONTROLS or unicodedata.category(ch)[0] != "C")


def clean_text(text: str) -> str:
    """Normalise newlines, remove control/zero-width characters and tidy whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u00a0", " ").replace("\t", " ")
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _strip_controls(cleaned)

    lines: list[str] = []
    previous_blank = True
    for raw_line in cleaned.split("\n"):
        line = _SPACE_RUN_RE.sub(" ", raw_line).strip()
        if not line:
            if lines and not previous_blank:
                lines.append("")
            previous_blank = True
            continue
        lines.append(line)
        previous_blank = False
    return "\n".join(lines).strip()


def clean_markdown_text(text: str) -> str:
    """Remove Markdown presentation syntax while keeping words and structure."""
    cleaned = clean_text(text)
    lines: list[str] = []
    in_fence = False
    for line in cleaned.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if not in_fence:
            if stripped in {"---", "***", "___", "- - -"}:
                continue
            stripped = re.sub(r"^#{1,6}\s+", "", stripped)
            stripped = re.sub(r"^>\s?", "", stripped)
            stripped = re.sub(r"^[-*+]\s+", "", stripped)
            stripped = re.sub(r"^\d+[.)]\s+", "", stripped)
            stripped = _IMAGE_RE.sub(r"\1", stripped)
            stripped = _LINK_RE.sub(r"\1", stripped)
            stripped = _BOLD_RE.sub(r"\1", stripped)
            stripped = _UNDERSCORE_BOLD_RE.sub(r"\1", stripped)
            stripped = _STRIKE_RE.sub(r"\1", stripped)
            stripped = _INLINE_CODE_RE.sub(r"\1", stripped)
            stripped = stripped.replace("**", "").replace("__", "")
        lines.append(stripped)
    return clean_text("\n".join(lines))


def is_meaningful(text: str) -> bool:
    """True when the text contains at least one letter or digit."""
    return any(ch.isalnum() for ch in text)
