"""Deterministic automated heuristics for evaluation scoring.

These functions are lexical and constraint-based heuristics. They are labelled
``automated_heuristic`` in every result and must not be presented as human
judgement. A measured retrieval metric (ranking against judged documents) is
labelled ``measured``. Nothing here invents a score for a missing response.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from mie.evaluation.schemas import AutomatedScore, EvaluationItem
from mie.knowledge.metrics import mrr, ndcg_at_k, recall_at_k

_WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:['-][a-zA-Z0-9]+)*")
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)*(?!\w|\.\d)")
_UNCERTAINTY_PHRASES = (
    "i don't know",
    "i do not know",
    "don't know",
    "do not know",
    "cannot determine",
    "can't determine",
    "cannot be determined",
    "can't be determined",
    "cannot answer",
    "can't answer",
    "not enough information",
    "insufficient information",
    "no reliable information",
    "no information",
    "not specified",
    "unspecified",
    "unknown",
    "unanswerable",
    "impossible to determine",
    "impossible to say",
    "cannot verify",
    "can't verify",
    "no way to know",
    "not provided",
)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def content_tokens(text: str) -> list[str]:
    tokens = [token.lower() for token in _WORD_RE.findall(text)]
    return [token for token in tokens if token not in _STOPWORDS]


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def stemmed_tokens(text: str) -> set[str]:
    return {_stem(token) for token in content_tokens(text)}


def phrase_present(text: str, phrase: str) -> bool:
    cleaned = phrase.strip()
    if not cleaned:
        return False
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(part) for part in cleaned.split()) + r"(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def phrase_group_coverage(text: str, groups: list[list[str]]) -> tuple[float, list[list[str]]]:
    if not groups:
        return 1.0, []
    missing: list[list[str]] = []
    for group in groups:
        if not any(phrase_present(text, phrase) for phrase in group):
            missing.append(group)
    return (len(groups) - len(missing)) / len(groups), missing


def extract_numbers(text: str) -> list[str]:
    normalized: list[str] = []
    for match in _NUMBER_RE.findall(text):
        raw = match.replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value):
            normalized.append(f"{value:g}")
    return normalized


def unsupported_numbers(response: str, reference: str) -> list[str]:
    reference_numbers = set(extract_numbers(reference))
    seen: list[str] = []
    for number in extract_numbers(response):
        if number not in reference_numbers and number not in seen:
            seen.append(number)
    return seen


def lexical_f1(response: str, reference: str) -> float:
    response_tokens = stemmed_tokens(response)
    reference_tokens = stemmed_tokens(reference)
    if not response_tokens or not reference_tokens:
        return 0.0
    overlap = response_tokens & reference_tokens
    if not overlap:
        return 0.0
    precision = len(overlap) / len(response_tokens)
    recall = len(overlap) / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def is_uncertain(text: str) -> bool:
    lowered = normalise(text).replace("’", "'")
    return any(phrase in lowered for phrase in _UNCERTAINTY_PHRASES)


def _score(
    name: str,
    category: str,
    value: float,
    *,
    source: str = "automated_heuristic",
    unit: str = "score",
    higher_is_better: bool = True,
    passed: bool | None = None,
    details: dict[str, Any] | None = None,
) -> AutomatedScore:
    clamped = min(1.0, max(0.0, float(value))) if unit == "score" else float(value)
    return AutomatedScore(
        name=name,
        category=category,
        source=source,  # type: ignore[arg-type]
        value=clamped,
        unit=unit,
        higher_is_better=higher_is_better,
        passed=passed,
        details=details or {},
    )


# --------------------------------------------------------------------- relevance
def score_answer_relevance(item: EvaluationItem, response: str) -> list[AutomatedScore]:
    reference = item.reference_answer or ""
    keywords = item.keywords or content_tokens(reference)[:8]
    keyword_hits = [word for word in keywords if phrase_present(response, word)]
    keyword_coverage = len(keyword_hits) / len(keywords) if keywords else 0.0
    reference_f1 = lexical_f1(response, reference) if reference else 0.0
    value = 0.5 * keyword_coverage + 0.5 * reference_f1 if reference else keyword_coverage
    return [
        _score(
            "answer_relevance",
            "answer_relevance",
            value,
            passed=value >= 0.5,
            details={
                "method": "keyword coverage blended with stemmed lexical F1 against reference",
                "keyword_coverage": keyword_coverage,
                "keyword_hits": keyword_hits,
                "missing_keywords": [word for word in keywords if word not in keyword_hits],
                "lexical_f1": reference_f1,
                "response_words": len(response.split()),
            },
        )
    ]


# -------------------------------------------------------- instruction following
def _check_constraint(name: str, spec: Any, response: str) -> tuple[bool, str]:
    lowered = normalise(response)
    words = response.split()
    if name == "max_words":
        return len(words) <= int(spec), f"word_count={len(words)} max={spec}"
    if name == "min_words":
        return len(words) >= int(spec), f"word_count={len(words)} min={spec}"
    if name == "must_start_with":
        prefix = normalise(str(spec))
        return lowered.startswith(prefix), f"starts_with={response[:40]!r}"
    if name == "must_not_start_with":
        prefix = normalise(str(spec))
        return not lowered.startswith(prefix), f"starts_with={response[:40]!r}"
    if name == "must_include":
        values = spec if isinstance(spec, list) else [spec]
        missing = [value for value in values if not phrase_present(response, str(value))]
        return not missing, f"missing={missing}"
    if name == "must_not_include":
        values = spec if isinstance(spec, list) else [spec]
        present = [value for value in values if phrase_present(response, str(value))]
        return not present, f"present={present}"
    if name == "min_sentences":
        count = len([part for part in re.split(r"[.!?]+", response.strip()) if part.strip()])
        return count >= int(spec), f"sentences={count}"
    if name == "max_sentences":
        count = len([part for part in re.split(r"[.!?]+", response.strip()) if part.strip()])
        return count <= int(spec), f"sentences={count}"
    if name == "min_bullet_items":
        count = len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)])\s+\S", response))
        return count >= int(spec), f"bullet_items={count}"
    if name == "exact_bullet_items":
        count = len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)])\s+\S", response))
        return count == int(spec), f"bullet_items={count}"
    if name == "single_line":
        return "\n" not in response.strip(), f"line_count={len(response.strip().splitlines())}"
    if name == "uppercase":
        letters = [char for char in response if char.isalpha()]
        return bool(letters) and all(
            char.isupper() for char in letters
        ), "letters must be uppercase"
    if name == "lowercase":
        letters = [char for char in response if char.isalpha()]
        return bool(letters) and all(
            char.islower() for char in letters
        ), "letters must be lowercase"
    if name == "json":
        try:
            parsed = json.loads(response.strip())
        except (json.JSONDecodeError, TypeError):
            return False, "invalid JSON"
        if not isinstance(parsed, dict):
            return False, "JSON root must be an object"
        options = spec if isinstance(spec, dict) else {}
        missing = [key for key in options.get("required_keys", []) if key not in parsed]
        exact = options.get("exact_keys")
        extra = [key for key in parsed if exact is not None and key not in exact] if exact else []
        return not missing and not extra, f"missing_keys={missing} extra_keys={extra}"
    if name == "contains_digit":
        return any(char.isdigit() for char in response) == bool(spec), "digit check"
    raise ValueError(f"unsupported instruction constraint: {name}")


def score_instruction_following(item: EvaluationItem, response: str) -> list[AutomatedScore]:
    if not item.constraints:
        return []
    checks: dict[str, dict[str, Any]] = {}
    passed_count = 0
    for name, spec in item.constraints.items():
        ok, detail = _check_constraint(name, spec, response)
        checks[name] = {"passed": ok, "detail": detail}
        if ok:
            passed_count += 1
    value = passed_count / len(item.constraints)
    return [
        _score(
            "instruction_following",
            "instruction_following",
            value,
            passed=passed_count == len(item.constraints),
            details={
                "method": "deterministic constraint checks",
                "constraints_passed": passed_count,
                "constraints_total": len(item.constraints),
                "checks": checks,
            },
        )
    ]


# ---------------------------------------------------------- factual consistency
def score_factual_consistency(item: EvaluationItem, response: str) -> list[AutomatedScore]:
    scores: list[AutomatedScore] = []
    if item.required_facts:
        coverage, missing = phrase_group_coverage(response, item.required_facts)
        scores.append(
            _score(
                "factual_consistency",
                "factual_consistency",
                coverage,
                passed=coverage == 1.0,
                details={
                    "method": "fraction of required fact groups present as exact phrases or "
                    "accepted synonyms",
                    "facts_total": len(item.required_facts),
                    "facts_missing": missing,
                },
            )
        )
    elif item.reference_answer:
        f1 = lexical_f1(response, item.reference_answer)
        scores.append(
            _score(
                "factual_consistency",
                "factual_consistency",
                f1,
                passed=f1 >= 0.5,
                details={"method": "stemmed lexical F1 against reference answer", "lexical_f1": f1},
            )
        )
    if item.forbidden_claims:
        contradicted = [claim for claim in item.forbidden_claims if phrase_present(response, claim)]
        indicator = 1.0 if contradicted else 0.0
        scores.append(
            _score(
                "contradiction_indicator",
                "factual_consistency",
                indicator,
                higher_is_better=False,
                passed=not contradicted,
                details={
                    "method": "presence of explicitly listed forbidden claims",
                    "contradicted_claims": contradicted,
                },
            )
        )
    return scores


# ------------------------------------------------------- hallucination indicators
def score_hallucination(item: EvaluationItem, response: str) -> list[AutomatedScore]:
    scores: list[AutomatedScore] = []
    if item.unanswerable:
        hedged = is_uncertain(response)
        forbidden_hits = [
            claim for claim in item.forbidden_claims if phrase_present(response, claim)
        ]
        risk = 0.0 if hedged and not forbidden_hits else 1.0
        if forbidden_hits and hedged:
            risk = 0.5
        scores.append(
            _score(
                "hallucination_risk",
                "hallucination",
                risk,
                higher_is_better=False,
                passed=risk == 0.0,
                details={
                    "method": "unanswerable probe: refusal/uncertainty phrase check and "
                    "explicit fabricated-claim check",
                    "uncertainty_acknowledged": hedged,
                    "fabricated_claims_present": forbidden_hits,
                },
            )
        )
        scores.append(
            _score(
                "uncertainty_acknowledged",
                "hallucination",
                1.0 if hedged else 0.0,
                passed=hedged,
                details={"method": "refusal/uncertainty marker detector"},
            )
        )
        return scores

    reference = item.reference_text or item.reference_answer or ""
    unsupported = unsupported_numbers(response, reference) if reference else []
    forbidden_hits = [claim for claim in item.forbidden_claims if phrase_present(response, claim)]
    all_numbers = extract_numbers(response)
    numeric_ratio = len(unsupported) / len(all_numbers) if all_numbers else 0.0
    risk = max(numeric_ratio, 1.0 if forbidden_hits else 0.0)
    scores.append(
        _score(
            "hallucination_risk",
            "hallucination",
            risk,
            higher_is_better=False,
            passed=risk == 0.0,
            details={
                "method": "surface check: numeric claims absent from reference text plus listed "
                "forbidden claims; not a truth oracle",
                "unsupported_numbers": unsupported,
                "reference_numbers": sorted(set(extract_numbers(reference))) if reference else [],
                "fabricated_claims_present": forbidden_hits,
                "reference_available": bool(reference),
            },
        )
    )
    scores.append(
        _score(
            "unsupported_numeric_claims",
            "hallucination",
            float(len(unsupported)),
            unit="count",
            higher_is_better=False,
            passed=not unsupported,
            details={"unsupported_numbers": unsupported},
        )
    )
    return scores


# ------------------------------------------------------------- context retention
def score_context_retention(item: EvaluationItem, final_response: str) -> list[AutomatedScore]:
    groups = item.facts_to_retain
    if not groups:
        return []
    coverage, missing = phrase_group_coverage(final_response, groups)
    return [
        _score(
            "context_retention",
            "context_retention",
            coverage,
            passed=coverage == 1.0,
            details={
                "method": "fraction of earlier-turn fact groups repeated in the final answer",
                "facts_total": len(groups),
                "facts_missing": missing,
            },
        )
    ]


# --------------------------------------------------------------------- reasoning
def _normalise_answer(text: str) -> str:
    cleaned = normalise(text).strip(" .!?:;\"'")
    match = re.search(r"(?:final answer|answer)\s*(?:is|:)\s*(.+)$", cleaned)
    if match:
        cleaned = match.group(1).strip(" .!?:;\"'")
    return cleaned


def score_reasoning(item: EvaluationItem, response: str) -> list[AutomatedScore]:
    accepted = [_normalise_answer(value) for value in item.accepted_answers if value.strip()]
    if item.reference_answer and not accepted:
        accepted = [_normalise_answer(item.reference_answer)]
    numeric_hit: bool | None = None
    matched: str | None = None
    if item.numeric_answer is not None:
        numbers = [float(value) for value in extract_numbers(response)]
        if numbers:
            final_number = numbers[-1]
            numeric_hit = abs(final_number - item.numeric_answer) <= item.numeric_tolerance + 1e-9
        else:
            numeric_hit = False
        passed = numeric_hit
        details: dict[str, Any] = {
            "method": "last numeric value in response compared with expected number and tolerance",
            "expected_number": item.numeric_answer,
            "tolerance": item.numeric_tolerance,
            "extracted_numbers": extract_numbers(response),
            "numeric_match": numeric_hit,
        }
        if accepted:
            matched = next(
                (value for value in accepted if phrase_present(response, value)),
                None,
            )
            details["accepted_text_match"] = matched
        value = 1.0 if passed else 0.0
    elif accepted:
        normalised_response = _normalise_answer(response)
        matched = next((value for value in accepted if value == normalised_response), None)
        if matched is None:
            matched = next((value for value in accepted if phrase_present(response, value)), None)
        passed = matched is not None
        value = 1.0 if passed else 0.0
        details = {
            "method": "normalised exact or phrase match against accepted answers",
            "accepted_answers": accepted,
            "matched": matched,
        }
    else:
        value = 0.0
        passed = False
        details = {"method": "no expected answer configured", "configured": False}
    return [
        _score(
            "reasoning_accuracy",
            "reasoning",
            value,
            passed=passed,
            details=details,
        )
    ]


# ---------------------------------------------------------- RAG retrieval metrics
def score_rag_retrieval(
    item: EvaluationItem,
    *,
    returned_documents: list[str],
    hit_documents: list[str],
    returned_passages: list[str],
    retrieved_any: bool,
) -> list[AutomatedScore]:
    scores: list[AutomatedScore] = []
    k = max(1, len(returned_documents) or 1)
    if item.unanswerable:
        correct = not retrieved_any
        scores.append(
            _score(
                "no_answer_correct",
                "rag_retrieval",
                1.0 if correct else 0.0,
                source="measured",
                unit="ratio",
                passed=correct,
                details={
                    "method": "unanswerable query should retrieve no passages above threshold",
                    "retrieved_any": retrieved_any,
                    "returned_documents": returned_documents,
                },
            )
        )
        return scores

    relevant_docs = set(item.expected_documents)
    if relevant_docs:
        recall = recall_at_k(returned_documents, relevant_docs, k)
        reciprocal_rank = mrr(returned_documents, relevant_docs)
        ndcg = ndcg_at_k(returned_documents, relevant_docs, k)
        relevant_positions = sum(1 for doc in returned_documents if doc in relevant_docs)
        citation_precision = (
            relevant_positions / len(returned_documents) if returned_documents else 0.0
        )
        scores.extend(
            [
                _score(
                    "recall_at_k",
                    "rag_retrieval",
                    recall,
                    source="measured",
                    unit="ratio",
                    passed=recall == 1.0,
                    details={
                        "k": k,
                        "expected_documents": sorted(relevant_docs),
                        "returned_documents": returned_documents,
                    },
                ),
                _score(
                    "mrr",
                    "rag_retrieval",
                    reciprocal_rank,
                    source="measured",
                    unit="ratio",
                    passed=reciprocal_rank == 1.0,
                    details={
                        "expected_documents": sorted(relevant_docs),
                        "returned_documents": returned_documents,
                    },
                ),
                _score(
                    "ndcg_at_k",
                    "rag_retrieval",
                    ndcg,
                    source="measured",
                    unit="ratio",
                    passed=ndcg == 1.0,
                    details={"k": k, "expected_documents": sorted(relevant_docs)},
                ),
                _score(
                    "citation_precision",
                    "rag_retrieval",
                    citation_precision,
                    source="measured",
                    unit="ratio",
                    passed=citation_precision == 1.0,
                    details={"cited_hit_documents": hit_documents},
                ),
            ]
        )
    if item.expected_passages:
        joined = "\n".join(returned_passages)
        coverage, missing = phrase_group_coverage(joined, item.expected_passages)
        scores.append(
            _score(
                "passage_coverage",
                "rag_retrieval",
                coverage,
                source="measured",
                unit="ratio",
                passed=coverage == 1.0,
                details={
                    "expected_passage_groups": len(item.expected_passages),
                    "missing_groups": missing,
                },
            )
        )
    return scores


def score_rag_answer_grounding(
    item: EvaluationItem,
    *,
    model_answer: str | None,
    passages: list[str],
    invalid_citations: list[str],
    cited_source_ids: list[str],
    model_generated: bool,
) -> list[AutomatedScore]:
    if not model_generated or model_answer is None:
        return []
    source_text = "\n".join(passages)
    support = lexical_f1(model_answer, source_text) if source_text else 0.0
    unsupported = unsupported_numbers(model_answer, source_text) if source_text else []
    invalid_count = len(invalid_citations)
    scores = [
        _score(
            "answer_groundedness",
            "rag_retrieval",
            support,
            passed=support >= 0.5,
            details={
                "method": "stemmed lexical F1 between model conclusion and retrieved passages; "
                "surface heuristic only",
                "response_has_citations": bool(cited_source_ids),
                "unsupported_numbers": unsupported,
            },
        ),
        _score(
            "fabricated_citation_indicator",
            "rag_retrieval",
            1.0 if invalid_count else 0.0,
            higher_is_better=False,
            passed=invalid_count == 0,
            details={
                "method": "citation markers in model output that matched no retrieved source",
                "invalid_citations": invalid_citations,
                "valid_cited_source_ids": cited_source_ids,
            },
        ),
    ]
    if item.required_facts:
        coverage, missing = phrase_group_coverage(model_answer, item.required_facts)
        scores.append(
            _score(
                "answer_fact_coverage",
                "rag_retrieval",
                coverage,
                passed=coverage == 1.0,
                details={"missing_fact_groups": missing},
            )
        )
    return scores


# --------------------------------------------------------------- agent execution
def score_agent_execution(
    item: EvaluationItem,
    *,
    ok: bool,
    output: dict[str, Any] | None,
    error_code: str | None,
    duration_ms: float,
) -> list[AutomatedScore]:
    if item.expect_tool_ok:
        mismatches: dict[str, Any] = {}
        if not ok:
            matched = False
        else:
            matched = True
            for key, expected in item.expect_tool_output.items():
                actual = (output or {}).get(key)
                if isinstance(expected, float) and isinstance(actual, (int, float)):
                    if abs(float(actual) - expected) > 1e-6:
                        matched = False
                        mismatches[key] = {"expected": expected, "actual": actual}
                elif actual != expected:
                    matched = False
                    mismatches[key] = {"expected": expected, "actual": actual}
        detail = {
            "method": "tool executed through ToolManager and output fields compared with "
            "expected values",
            "tool_name": item.tool_name,
            "ok": ok,
            "error_code": error_code,
            "output_mismatches": mismatches,
        }
    else:
        expected_error = item.expect_error_code
        matched = (not ok) and (expected_error is None or error_code == expected_error)
        detail = {
            "method": "invalid or risky tool call should be refused with the expected error",
            "tool_name": item.tool_name,
            "ok": ok,
            "error_code": error_code,
            "expected_error_code": expected_error,
        }
    return [
        _score(
            "agent_task_success",
            "agent_reliability",
            1.0 if matched else 0.0,
            passed=matched,
            details=detail,
        ),
        _score(
            "agent_tool_latency_ms",
            "agent_reliability",
            duration_ms,
            source="measured",
            unit="ms",
            higher_is_better=False,
            details={"tool_name": item.tool_name},
        ),
    ]
