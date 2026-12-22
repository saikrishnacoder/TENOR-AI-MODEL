"""Text helpers shared by chunking, embedding, retrieval and evaluation."""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[{\"'])|(?<=\n)\s*(?=\n)")

#: Common English function words that add noise to lexical matching. Negations
#: ("no", "not", "nor") stay so an exclusion is never silently dropped.
STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me might more most my myself now of off on once only or
    other our ours ourselves out over own same she should so some such than that the their
    theirs them themselves then there these they this those through to too under until up
    very was we were what when where which while who whom why will with would you your
    yours yourself yourselves
    """.split()  # noqa: SIM905 - a literal word list is the clearest form
)


def normalize_text(text: str) -> str:
    """Lowercase, Unicode-normalise and collapse whitespace for matching."""
    normalised = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", normalised).strip()


def stem(token: str) -> str:
    """Small deterministic suffix stripper; the same rule applies to queries and text."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("sses") and len(token) > 5:
        token = token[:-2]
    elif token.endswith("s") and not token.endswith(("ss", "us", "is")):
        token = token[:-1]
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    return token


def raw_tokens(text: str) -> list[str]:
    """Normalised word tokens without stopword or stemming changes."""
    normalised = normalize_text(text)
    return [token for token in _TOKEN_RE.findall(normalised) if len(token) > 1 or token.isdigit()]


def tokenize(text: str, *, drop_stopwords: bool = True, stem_tokens: bool = True) -> list[str]:
    """Return searchable tokens in reading order."""
    tokens: list[str] = []
    for raw in raw_tokens(text):
        if drop_stopwords and raw in STOPWORDS:
            continue
        tokens.append(stem(raw) if stem_tokens else raw)
    return tokens


def unique_terms(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Ordered unique stemmed terms for FTS and matched-term reporting."""
    seen: set[str] = set()
    terms: list[str] = []
    for term in tokenize(text, drop_stopwords=drop_stopwords):
        if term not in seen:
            seen.add(term)
            terms.append(term)
    return terms


def count_tokens(text: str) -> int:
    """Conservative token estimate used for budgets (roughly four characters each)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentence-like units without dropping punctuation."""
    parts = [part.strip() for part in _SENTENCE_BREAK_RE.split(text) if part and part.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def snippet(text: str, limit: int = 180) -> str:
    """Short single-line preview for logs and explanations."""
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"
