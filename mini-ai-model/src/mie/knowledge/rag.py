"""Grounded answering: keep verbatim retrieved facts separate from model text.

Citations are assigned only to passages actually returned by the retriever.
Any citation marker in model output that does not match a retrieved source is
removed and reported, so a fabricated reference cannot reach the citation list.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Callable
from typing import Any

from mie.core.exceptions import MieError
from mie.knowledge.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt
from mie.knowledge.retriever import KnowledgeRetriever
from mie.knowledge.schemas import (
    Citation,
    RAGAnswer,
    RetrievedFact,
    validate_owner_id,
)

logger = logging.getLogger("mie.knowledge.rag")

Generator = Callable[[str, str], Any]
_CITATION_RE = re.compile(r"\[[Ss](\d+)\]")


def extract_citation_ids(text: str) -> list[str]:
    """Return unique normalised citation ids (``S1``) in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_RE.finditer(text):
        source_id = f"S{int(match.group(1))}"
        if source_id not in seen:
            seen.add(source_id)
            ordered.append(source_id)
    return ordered


def validate_and_clean_citations(
    text: str, valid_source_ids: list[str]
) -> tuple[str, list[str], list[str], list[str]]:
    """Remove markers for non-retrieved sources and report citation problems."""
    valid = set(valid_source_ids)
    cited: list[str] = []
    invalid: list[str] = []
    for source_id in extract_citation_ids(text):
        if source_id in valid:
            cited.append(source_id)
        else:
            invalid.append(source_id)

    def replace(match: re.Match[str]) -> str:
        source_id = f"S{int(match.group(1))}"
        return match.group(0) if source_id in valid else ""

    cleaned = _CITATION_RE.sub(replace, text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:!?])", r"\1", cleaned).strip()

    warnings: list[str] = []
    if invalid:
        warnings.append(
            "Removed citation markers that did not match a retrieved source: " + ", ".join(invalid)
        )
    if not cited:
        warnings.append("Model conclusion did not cite any retrieved source.")
    return cleaned, cited, invalid, warnings


def _result_text(result: Any) -> str | None:
    if isinstance(result, str):
        return result
    text = getattr(result, "text", None)
    if isinstance(text, str):
        return text
    if isinstance(result, dict) and isinstance(result.get("text"), str):
        return result["text"]
    return None


def _result_attr(result: Any, name: str) -> Any:
    if isinstance(result, dict):
        return result.get(name)
    return getattr(result, name, None)


def _stats_dict(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            dumped = dump(mode="json")
            return dumped if isinstance(dumped, dict) else None
        except Exception:  # noqa: BLE001 - stats are best-effort telemetry
            return None
    return None


class RAGAnswerer:
    """Retrieve sources, expose them as facts, then optionally call a local model."""

    def __init__(self, retriever: KnowledgeRetriever) -> None:
        self.retriever = retriever

    def answer(
        self,
        owner_id: str,
        query: str,
        *,
        limit: int = 5,
        document_ids: list[str] | None = None,
        min_score: float | None = None,
        max_context_tokens: int | None = None,
        max_per_document: int | None = None,
        generate: bool = True,
        generator: Generator | None = None,
    ) -> RAGAnswer:
        started = time.perf_counter()
        trace_id = uuid.uuid4().hex
        owner = validate_owner_id(owner_id)
        retrieval = self.retriever.retrieve(
            owner,
            query,
            limit=limit,
            document_ids=document_ids,
            min_score=min_score,
            max_context_tokens=max_context_tokens,
            max_per_document=max_per_document,
        )
        retrieval_ms = retrieval.elapsed_ms
        base: dict[str, Any] = {
            "owner_id": owner,
            "query": retrieval.query,
            "retrieval": retrieval,
            "prompt_version": PROMPT_VERSION,
            "trace_id": trace_id,
            "retrieval_elapsed_ms": retrieval_ms,
        }

        def finish(**values: Any) -> RAGAnswer:
            elapsed = (time.perf_counter() - started) * 1000.0
            return RAGAnswer(elapsed_ms=elapsed, **base, **values)

        if not retrieval.found:
            logger.info(
                "knowledge.answer trace=%s owner=%s found=false hits=0 elapsed_ms=%.1f",
                trace_id,
                owner,
                (time.perf_counter() - started) * 1000.0,
            )
            return finish(
                found=False,
                answer_kind="no_sources",
                conclusion_status="no_sources",
                model_generated=False,
                model_answer=None,
                retrieved_facts=[],
                citations=[],
                cited_source_ids=[],
                invalid_citations=[],
                citation_warnings=[],
                generation_elapsed_ms=0.0,
                note=(
                    "No relevant passages were found in this owner's documents; "
                    "no model answer was generated."
                ),
            )

        facts = [
            RetrievedFact(
                source_id=hit.source_id,
                document_id=hit.document_id,
                filename=hit.filename,
                locator=hit.locator,
                passage=hit.text,
                score=hit.score,
            )
            for hit in retrieval.hits
        ]
        citations = [
            Citation(
                source_id=hit.source_id,
                document_id=hit.document_id,
                filename=hit.filename,
                title=hit.title,
                chunk_id=hit.chunk_id,
                locator=hit.locator,
                passage=hit.text,
                score=hit.score,
            )
            for hit in retrieval.hits
        ]
        valid_ids = [citation.source_id for citation in citations]

        if not generate:
            return finish(
                found=True,
                answer_kind="retrieved_facts_only",
                conclusion_status="not_generated",
                model_generated=False,
                model_answer=None,
                retrieved_facts=facts,
                citations=citations,
                cited_source_ids=[],
                invalid_citations=[],
                citation_warnings=[],
                generation_elapsed_ms=0.0,
                note=(
                    "Only retrieved facts (verbatim source passages) are shown; "
                    "model conclusion generation was disabled."
                ),
            )

        if generator is None:
            return finish(
                found=True,
                answer_kind="retrieved_facts_only",
                conclusion_status="unavailable",
                model_generated=False,
                model_answer=None,
                retrieved_facts=facts,
                citations=citations,
                cited_source_ids=[],
                invalid_citations=[],
                citation_warnings=[],
                generation_error="No local model generator is available.",
                generation_elapsed_ms=0.0,
                note=(
                    "Retrieved facts are verbatim excerpts from this owner's documents. "
                    "No local model conclusion was generated."
                ),
            )

        prompt = build_user_prompt(retrieval.query, retrieval.hits)
        generation_started = time.perf_counter()
        try:
            result = generator(prompt, SYSTEM_PROMPT)
        except MieError as exc:
            generation_ms = (time.perf_counter() - generation_started) * 1000.0
            logger.info(
                "knowledge.answer trace=%s owner=%s generation_error=%s",
                trace_id,
                owner,
                exc.code,
            )
            return finish(
                found=True,
                answer_kind="retrieved_facts_only",
                conclusion_status="unavailable",
                model_generated=False,
                model_answer=None,
                retrieved_facts=facts,
                citations=citations,
                cited_source_ids=[],
                invalid_citations=[],
                citation_warnings=[],
                generation_error=f"{exc.code}: {exc}",
                generation_elapsed_ms=generation_ms,
                note=(
                    "Retrieved facts are verbatim excerpts from this owner's documents. "
                    "The local model could not produce a conclusion; no model text is shown."
                ),
            )
        except Exception as exc:  # noqa: BLE001 - keep retrieved evidence if generation breaks
            generation_ms = (time.perf_counter() - generation_started) * 1000.0
            logger.exception("knowledge.answer trace=%s generation failed", trace_id)
            return finish(
                found=True,
                answer_kind="retrieved_facts_only",
                conclusion_status="unavailable",
                model_generated=False,
                model_answer=None,
                retrieved_facts=facts,
                citations=citations,
                cited_source_ids=[],
                invalid_citations=[],
                citation_warnings=[],
                generation_error=f"generation_failed: {type(exc).__name__}: {exc}",
                generation_elapsed_ms=generation_ms,
                note=(
                    "Retrieved facts are verbatim excerpts from this owner's documents. "
                    "The local model failed; no model text is shown."
                ),
            )
        generation_ms = (time.perf_counter() - generation_started) * 1000.0
        raw_text = _result_text(result)
        if raw_text is None or not raw_text.strip():
            return finish(
                found=True,
                answer_kind="retrieved_facts_only",
                conclusion_status="unavailable",
                model_generated=False,
                model_answer=None,
                retrieved_facts=facts,
                citations=citations,
                cited_source_ids=[],
                invalid_citations=[],
                citation_warnings=[],
                generation_error="The local model returned no text.",
                generation_elapsed_ms=generation_ms,
                note=(
                    "Retrieved facts are verbatim excerpts from this owner's documents. "
                    "The local model returned no conclusion."
                ),
            )

        cleaned, cited_ids, invalid_ids, warnings = validate_and_clean_citations(
            raw_text, valid_ids
        )
        if not cleaned:
            return finish(
                found=True,
                answer_kind="retrieved_facts_only",
                conclusion_status="unavailable",
                model_generated=False,
                model_answer=None,
                retrieved_facts=facts,
                citations=citations,
                cited_source_ids=[],
                invalid_citations=invalid_ids,
                citation_warnings=warnings,
                generation_error="The model output contained only invalid citation markers.",
                generation_elapsed_ms=generation_ms,
                note=(
                    "Retrieved facts are verbatim excerpts from this owner's documents. "
                    "The model conclusion was discarded because it had no valid content."
                ),
            )

        model_id = _result_attr(result, "model_id")
        stats = _stats_dict(_result_attr(result, "stats"))
        logger.info(
            "knowledge.answer trace=%s owner=%s found=true hits=%d cited=%s invalid=%s "
            "model=%s generation_ms=%.1f elapsed_ms=%.1f",
            trace_id,
            owner,
            len(facts),
            cited_ids,
            invalid_ids,
            model_id,
            generation_ms,
            (time.perf_counter() - started) * 1000.0,
        )
        return finish(
            found=True,
            answer_kind="retrieved_facts_and_model_conclusion",
            conclusion_status="generated",
            model_generated=True,
            model_answer=cleaned,
            retrieved_facts=facts,
            citations=citations,
            cited_source_ids=cited_ids,
            invalid_citations=invalid_ids,
            citation_warnings=warnings,
            generation_model_id=str(model_id) if model_id is not None else None,
            generation_stats=stats,
            generation_elapsed_ms=generation_ms,
            note=(
                "retrieved_facts are verbatim passages from this owner's documents. "
                "model_answer is model-generated text and is shown separately; verify it against "
                "the cited retrieved facts."
            ),
        )
