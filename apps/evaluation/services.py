"""Evaluation: benchmark cases, hallucination and citation checks, regressions."""
from __future__ import annotations

import re
import time

from django.conf import settings
from django.utils import timezone

from apps.core.inference import backend_for
from apps.knowledge import services as knowledge
from inference.base import ChatMessage, InferenceError

from .models import EvalCase, EvalResult, EvalRun, EvalSuite

_CITATION = re.compile(r"\[\d+\]")


def _check_case(case: EvalCase, output: str) -> tuple[bool, list[str]]:
    notes: list[str] = []
    lowered = output.lower()
    passed = True
    for term in case.expected_terms:
        if term not in lowered:
            passed = False
            notes.append(f"missing expected text: {term!r}")
    if case.expect_citation and not _CITATION.search(output):
        passed = False
        notes.append("answer did not cite a knowledge source")
    if not output.strip():
        passed = False
        notes.append("empty answer")
    return passed, notes


def run_suite(suite: EvalSuite, *, backend=None, model: str | None = None) -> EvalRun:
    backend = backend or backend_for()
    run = EvalRun.objects.create(
        suite=suite,
        status=EvalRun.Status.RUNNING,
        backend=getattr(backend, "name", ""),
        model=model or settings.AI_DEFAULT_MODEL,
    )
    results: list[EvalResult] = []
    passed = 0
    latencies: list[int] = []
    tokens = 0
    for case in suite.cases.all():
        context = ""
        hits = knowledge.search(case.prompt, top_k=4)
        if hits:
            context = knowledge.context_block(hits, max_chars=2000)
        system = (
            "You are the evaluated agent. Answer using the provided context and cite sources as [1], [2]."
            if context
            else "You are the evaluated agent. Answer the instruction directly."
        )
        messages = [ChatMessage("system", system), ChatMessage("user", f"{case.prompt}\n\nContext:\n{context}" if context else case.prompt)]
        started = time.perf_counter()
        case_tokens = 0
        try:
            generation = backend.generate(messages, max_tokens=400, temperature=0.1)
            output = generation.text
            case_tokens = generation.usage.total_tokens
            tokens += case_tokens
            error = ""
        except InferenceError as exc:
            output, error = "", str(exc)
        latency_ms = int((time.perf_counter() - started) * 1000)
        latencies.append(latency_ms)
        ok, notes = _check_case(case, output)
        if error:
            ok, notes = False, notes + [f"inference error: {error}"]
        if case.max_latency_ms and latency_ms > case.max_latency_ms:
            ok = False
            notes.append(f"latency {latency_ms}ms exceeded {case.max_latency_ms}ms")
        passed += int(ok)
        results.append(
            EvalResult(
                run=run,
                case=case,
                passed=ok,
                output=output[:8000],
                latency_ms=latency_ms,
                tokens=case_tokens,
                notes="; ".join(notes),
            )
        )
    EvalResult.objects.bulk_create(results)

    total = len(results)
    metrics = {
        "cases": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "avg_latency_ms": int(sum(latencies) / len(latencies)) if latencies else 0,
        "tokens": tokens,
        "hallucination_flags": sum(1 for r in results if "cite" in r.notes),
    }
    run.metrics = metrics
    run.status = EvalRun.Status.SUCCEEDED if total and passed == total else EvalRun.Status.FAILED
    run.finished_at = timezone.now()
    run.save(update_fields=("metrics", "status", "finished_at", "updated_at"))
    return run


def regression_gate_passed(suite: EvalSuite, run: EvalRun) -> bool:
    return bool(run.metrics.get("cases")) and run.metrics.get("passed") == run.metrics.get("cases")
