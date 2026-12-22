"""Benchmark reports, summaries, comparison, regression checks and export.

Summaries are computed only from recorded item results and measured telemetry.
Automated heuristic scores, measured retrieval metrics and human evaluations stay
in separate fields and are compared separately.
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from typing import Any, Literal

from mie.evaluation.schemas import (
    BenchmarkReport,
    CategorySummary,
    EvaluationRun,
    HumanEvaluation,
    HumanSummary,
    ItemResult,
    MetricAggregate,
    MetricComparison,
    PerformanceComparison,
    PerformanceSummary,
    RegressionFinding,
    RegressionReport,
    RunComparison,
    RunSummary,
)

LIMITATIONS: list[str] = [
    "Automated heuristic scores are lexical, constraint-based or indicator-based surfaces; "
    "they are not semantic judges and are labelled separately from human evaluation.",
    "Hallucination indicators only detect listed forbidden claims, missing uncertainty markers "
    "and numbers absent from supplied reference text; they are not a truth oracle.",
    "Built-in datasets are small, author-written smoke/regression sets, not standardized "
    "public leaderboards; scores do not generalize beyond these tasks.",
    "A single run has no confidence interval; temperature 0 with a fixed seed improves "
    "repeatability but runtime nondeterminism (threading, kernels, hardware state) can still "
    "shift outputs slightly.",
    "Tokens per second is reported only when the inference runtime provides token statistics; "
    "otherwise it stays null rather than being estimated from character counts.",
    "Process RAM is resident set size sampled by the OS; GPU VRAM comes from nvidia-smi before "
    "and after work and is null when no NVIDIA GPU probe is available. Latency and memory are "
    "sensitive to other workloads on the machine.",
    "RAG evaluation runs against a three-document corpus with the locally configured embedding "
    "backend; results describe that retrieval setup, not open-domain RAG.",
    "Context retention uses short three-turn conversations and checks only facts in the final "
    "reply; long-context degradation is not measured.",
    "Agent reliability measures deterministic execution through the MIE ToolManager (valid "
    "outputs and refusal of invalid calls); it does not measure LLM planning or multi-step "
    "agent loops.",
    "Human evaluation is stored separately and starts empty; automated scores must never be "
    "reported as human ratings.",
]

REPEATABILITY: dict[str, Any] = {
    "deterministic_defaults": {
        "temperature": 0.0,
        "seed": 42,
        "top_p": 1.0,
        "repetition_penalty": 1.1,
    },
    "recorded_for_reproduction": [
        "dataset ids, versions and SHA-256 digests",
        "full run settings (max_tokens, sampling parameters, seed, top_k, context budget)",
        "resolved model id",
        "platform, CPU count, RAM, GPU and driver snapshot",
        "process RSS and GPU VRAM samples",
    ],
    "guidance": (
        "Re-run with the same model file, dataset digests and settings on a similarly loaded "
        "machine; for publication-quality numbers run several repetitions and report spread. "
        "Compare runs with the comparison and regression endpoints rather than across changed "
        "datasets or max_tokens settings."
    ),
}


def human_summary(evaluations: list[HumanEvaluation]) -> HumanSummary:
    reviewers = sorted({evaluation.reviewer for evaluation in evaluations})
    by_item: dict[str, list[float]] = defaultdict(list)
    for evaluation in evaluations:
        if evaluation.score is not None:
            by_item[evaluation.item_id].append(evaluation.score)
    item_means = [sum(values) / len(values) for values in by_item.values() if values]
    mean_score = sum(item_means) / len(item_means) if item_means else None
    return HumanSummary(
        evaluated_items=len(by_item),
        mean_score=mean_score,
        reviewer_count=len(reviewers),
        reviewers=reviewers,
    )


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarise_performance(
    items: list[ItemResult],
    *,
    run_window: dict[str, Any] | None = None,
) -> PerformanceSummary:
    latencies = [item.latency_ms for item in items if item.latency_ms is not None]
    tps = [item.tokens_per_second for item in items if item.tokens_per_second is not None]
    prompt_tokens = [item.prompt_tokens for item in items if item.prompt_tokens is not None]
    completion_tokens = [
        item.completion_tokens for item in items if item.completion_tokens is not None
    ]
    rss_before_values = [
        item.process_rss_mb_before for item in items if item.process_rss_mb_before is not None
    ]
    rss_after_values = [
        item.process_rss_mb_after for item in items if item.process_rss_mb_after is not None
    ]
    rss_peak_values = [
        item.process_rss_mb_peak for item in items if item.process_rss_mb_peak is not None
    ]
    vram_before_values = [
        item.gpu_vram_used_mb_before for item in items if item.gpu_vram_used_mb_before is not None
    ]
    vram_after_values = [
        item.gpu_vram_used_mb_after for item in items if item.gpu_vram_used_mb_after is not None
    ]
    vram_peak_values = [
        item.gpu_vram_used_mb_peak for item in items if item.gpu_vram_used_mb_peak is not None
    ]

    window = run_window or {}
    before = window.get("before") or {}
    after = window.get("after") or {}
    rss_before = before.get("process_rss_mb")
    if rss_before is None and rss_before_values:
        rss_before = rss_before_values[0]
    rss_after = after.get("process_rss_mb")
    if rss_after is None and rss_after_values:
        rss_after = rss_after_values[-1]
    rss_peak = window.get("peak_process_rss_mb")
    if rss_peak is None and rss_peak_values:
        rss_peak = max(rss_peak_values)
    rss_delta = rss_after - rss_before if rss_after is not None and rss_before is not None else None
    gpu_available = bool(before.get("gpu_available") or after.get("gpu_available"))
    if not gpu_available and vram_peak_values:
        gpu_available = True
    gpu_name = before.get("gpu_name") or after.get("gpu_name")
    vram_before = before.get("gpu_vram_used_mb")
    if vram_before is None and vram_before_values:
        vram_before = vram_before_values[0]
    vram_after = after.get("gpu_vram_used_mb")
    if vram_after is None and vram_after_values:
        vram_after = vram_after_values[-1]
    vram_peak = window.get("peak_gpu_vram_used_mb")
    if vram_peak is None and vram_peak_values:
        vram_peak = max(vram_peak_values)
    vram_delta = (
        vram_after - vram_before if vram_after is not None and vram_before is not None else None
    )

    notes: list[str] = []
    if not tps:
        notes.append("tokens_per_second is null: no item reported runtime token statistics")
    if not gpu_available:
        notes.append("GPU VRAM is null: no NVIDIA GPU probe was available")
    if not latencies:
        notes.append("latency is null: no timed items were executed")

    return PerformanceSummary(
        calls_measured=len(latencies),
        latency_ms_mean=sum(latencies) / len(latencies) if latencies else None,
        latency_ms_p50=_percentile(latencies, 0.5) if latencies else None,
        latency_ms_p95=_percentile(latencies, 0.95) if latencies else None,
        latency_ms_min=min(latencies) if latencies else None,
        latency_ms_max=max(latencies) if latencies else None,
        tokens_per_second_mean=sum(tps) / len(tps) if tps else None,
        tokens_per_second_samples=len(tps),
        prompt_tokens_total=sum(prompt_tokens),
        completion_tokens_total=sum(completion_tokens),
        process_rss_mb_before=rss_before,
        process_rss_mb_after=rss_after,
        process_rss_mb_peak=rss_peak,
        process_rss_mb_delta=rss_delta,
        system_available_mb_before=before.get("system_available_mb"),
        system_available_mb_after=after.get("system_available_mb"),
        gpu_name=gpu_name,
        gpu_available=gpu_available,
        gpu_vram_used_mb_before=vram_before,
        gpu_vram_used_mb_after=vram_after,
        gpu_vram_used_mb_peak=vram_peak,
        gpu_vram_delta_mb=vram_delta,
        notes=notes,
    )


def summarise_categories(items: list[ItemResult]) -> list[CategorySummary]:
    by_category: dict[str, list[ItemResult]] = defaultdict(list)
    for result in items:
        by_category[result.category].append(result)
    summaries: list[CategorySummary] = []
    for category in sorted(by_category):
        category_items = by_category[category]
        buckets: dict[tuple[str, str], list[Any]] = {}
        for result in category_items:
            for score in result.automated_scores:
                key = (score.name, score.source)
                buckets.setdefault(key, []).append(score)
        aggregates: list[MetricAggregate] = []
        for (name, source), scores in sorted(buckets.items()):
            values = [score.value for score in scores]
            aggregates.append(
                MetricAggregate(
                    category=category,
                    metric=name,
                    source=source,  # type: ignore[arg-type]
                    unit=scores[0].unit,
                    higher_is_better=scores[0].higher_is_better,
                    count=len(values),
                    mean=sum(values) / len(values),
                    min=min(values),
                    max=max(values),
                )
            )
        completed = sum(1 for result in category_items if result.error is None)
        summaries.append(
            CategorySummary(
                category=category,
                items_total=len(category_items),
                items_completed=completed,
                items_failed=len(category_items) - completed,
                metrics=aggregates,
            )
        )
    return summaries


def build_summary(
    items: list[ItemResult],
    *,
    run_window: dict[str, Any] | None = None,
    human: list[HumanEvaluation] | None = None,
) -> RunSummary:
    return RunSummary(
        categories=summarise_categories(items),
        performance=summarise_performance(items, run_window=run_window),
        human_evaluation=human_summary(human or []),
        limitations=list(LIMITATIONS),
        repeatability=dict(REPEATABILITY),
    )


def build_report(
    run: EvaluationRun,
    items: list[ItemResult],
    human: list[HumanEvaluation],
) -> BenchmarkReport:
    report_run = run.model_copy(deep=True)
    if report_run.summary is not None:
        report_run.summary.human_evaluation = human_summary(human)
    return BenchmarkReport(
        run=report_run,
        items=items,
        human_evaluation=human_summary(human),
        limitations=list(LIMITATIONS),
        repeatability=dict(REPEATABILITY),
    )


def _metric_map(
    report: BenchmarkReport,
) -> tuple[dict[tuple[str, str, str], MetricAggregate], list[HumanEvaluation]]:
    run = report.run
    mapping: dict[tuple[str, str, str], MetricAggregate] = {}
    if run.summary is not None:
        for category in run.summary.categories:
            for metric in category.metrics:
                mapping[(category.category, metric.metric, metric.source)] = metric
    return mapping, report.items


def _human_metric_comparison(
    baseline: BenchmarkReport,
    candidate: BenchmarkReport,
) -> list[MetricComparison]:
    base_human = baseline.human_evaluation
    cand_human = candidate.human_evaluation
    if base_human.mean_score is None or cand_human.mean_score is None:
        return []
    delta = cand_human.mean_score - base_human.mean_score
    winner: Literal["baseline", "candidate", "tie"]
    winner = "tie" if abs(delta) < 1e-12 else "candidate" if delta > 0 else "baseline"
    return [
        MetricComparison(
            category="human_evaluation",
            metric="human_mean_score",
            source="human",
            higher_is_better=True,
            baseline=base_human.mean_score,
            candidate=cand_human.mean_score,
            delta=delta,
            winner=winner,
        )
    ]


def compare_reports(
    baseline: BenchmarkReport,
    candidate: BenchmarkReport,
) -> RunComparison:
    warnings: list[str] = []
    base_sets = {(ref.dataset_id, ref.sha256, ref.item_count) for ref in baseline.run.datasets}
    cand_sets = {(ref.dataset_id, ref.sha256, ref.item_count) for ref in candidate.run.datasets}
    compatible = base_sets == cand_sets
    if not compatible:
        warnings.append(
            "Runs used different evaluation datasets or dataset versions; metric deltas are "
            "not directly comparable."
        )
    base_settings = baseline.run.settings.model_dump()
    cand_settings = candidate.run.settings.model_dump()
    for key in ("max_tokens", "temperature", "top_p", "repetition_penalty", "seed"):
        if base_settings.get(key) != cand_settings.get(key):
            warnings.append(
                f"Run setting {key!r} differs: baseline={base_settings.get(key)!r} "
                f"candidate={cand_settings.get(key)!r}."
            )
    if baseline.run.model_id != candidate.run.model_id:
        warnings.append(
            f"Different models: baseline={baseline.run.model_id!r} "
            f"candidate={candidate.run.model_id!r}."
        )

    base_metrics, _ = _metric_map(baseline)
    cand_metrics, _ = _metric_map(candidate)
    comparisons: list[MetricComparison] = []
    for key in sorted(set(base_metrics) | set(cand_metrics)):
        if key[2] == "human":
            continue
        base_metric = base_metrics.get(key)
        cand_metric = cand_metrics.get(key)
        if base_metric is None or cand_metric is None:
            warnings.append(
                f"Metric {key[1]!r} in category {key[0]!r} is missing from one run and was "
                "not compared."
            )
            continue
        if base_metric.unit != cand_metric.unit:
            warnings.append(f"Metric {key[1]!r} has different units across runs.")
            continue
        delta = cand_metric.mean - base_metric.mean
        higher = base_metric.higher_is_better
        if abs(delta) < 1e-12:
            winner: Literal["baseline", "candidate", "tie"] = "tie"
        elif (delta > 0) == higher:
            winner = "candidate"
        else:
            winner = "baseline"
        comparisons.append(
            MetricComparison(
                category=key[0],
                metric=key[1],
                source=base_metric.source,
                higher_is_better=higher,
                baseline=base_metric.mean,
                candidate=cand_metric.mean,
                delta=delta,
                winner=winner,
            )
        )

    perf_a = baseline.run.summary.performance if baseline.run.summary else PerformanceSummary()
    perf_b = candidate.run.summary.performance if candidate.run.summary else PerformanceSummary()
    perf_fields: list[tuple[str, str | None, str | None, bool]] = [
        ("latency_ms_mean", perf_a.latency_ms_mean, perf_b.latency_ms_mean, False),
        ("latency_ms_p50", perf_a.latency_ms_p50, perf_b.latency_ms_p50, False),
        ("latency_ms_p95", perf_a.latency_ms_p95, perf_b.latency_ms_p95, False),
        (
            "tokens_per_second_mean",
            perf_a.tokens_per_second_mean,
            perf_b.tokens_per_second_mean,
            True,
        ),
        (
            "process_rss_mb_peak",
            perf_a.process_rss_mb_peak,
            perf_b.process_rss_mb_peak,
            False,
        ),
        (
            "gpu_vram_used_mb_peak",
            perf_a.gpu_vram_used_mb_peak,
            perf_b.gpu_vram_used_mb_peak,
            False,
        ),
    ]
    performance: list[PerformanceComparison] = []
    for name, a_value, b_value, higher in perf_fields:
        delta_value = b_value - a_value if a_value is not None and b_value is not None else None
        performance.append(
            PerformanceComparison(
                metric=name,
                baseline=a_value,
                candidate=b_value,
                delta=delta_value,
                higher_is_better=higher,
            )
        )

    human_metrics = _human_metric_comparison(baseline, candidate)
    candidate_wins = sum(1 for item in comparisons if item.winner == "candidate")
    baseline_wins = sum(1 for item in comparisons if item.winner == "baseline")
    ties = sum(1 for item in comparisons if item.winner == "tie")
    summary = (
        f"Compared {len(comparisons)} automated/measured metrics: candidate better on "
        f"{candidate_wins}, baseline better on {baseline_wins}, tied on {ties}."
    )
    if not human_metrics:
        summary += " Human comparison skipped (human scores missing in one or both runs)."
    return RunComparison(
        baseline_run_id=baseline.run.run_id,
        candidate_run_id=candidate.run.run_id,
        baseline_model_id=baseline.run.model_id,
        candidate_model_id=candidate.run.model_id,
        compatible=compatible,
        warnings=warnings,
        metrics=comparisons,
        performance=performance,
        human_metrics=human_metrics,
        summary=summary,
    )


def regression_check(
    baseline: BenchmarkReport | None,
    candidate: BenchmarkReport,
    *,
    tolerance: float,
) -> RegressionReport:
    if baseline is None:
        return RegressionReport(
            candidate_run_id=candidate.run.run_id,
            status="no_baseline",
            tolerance=tolerance,
            summary="No earlier completed baseline run was available for this owner and model.",
        )
    comparison = compare_reports(baseline, candidate)
    regressions: list[RegressionFinding] = []
    improvements: list[RegressionFinding] = []
    unchanged = 0
    checked = 0
    for item in comparison.metrics:
        checked += 1
        delta = item.delta
        severity = 0.0
        is_regression = False
        if item.higher_is_better:
            is_regression = delta < -tolerance
            severity = max(0.0, -delta)
        else:
            is_regression = delta > tolerance
            severity = max(0.0, delta)
        finding = RegressionFinding(
            category=item.category,
            metric=item.metric,
            source=item.source,
            baseline=item.baseline,
            candidate=item.candidate,
            delta=delta,
            threshold=tolerance,
            higher_is_better=item.higher_is_better,
            severity=severity,
        )
        if is_regression:
            regressions.append(finding)
        elif (item.higher_is_better and delta > tolerance) or (
            not item.higher_is_better and delta < -tolerance
        ):
            improvements.append(finding)
        else:
            unchanged += 1
    human_regressions: list[RegressionFinding] = []
    for item in comparison.human_metrics:
        delta = item.delta
        if abs(delta) > tolerance:
            finding = RegressionFinding(
                category=item.category,
                metric=item.metric,
                source="human",
                baseline=item.baseline,
                candidate=item.candidate,
                delta=delta,
                threshold=tolerance,
                higher_is_better=True,
                severity=abs(delta),
            )
            if delta < 0:
                human_regressions.append(finding)
            else:
                improvements.append(finding)
    status: Literal["pass", "regression", "no_baseline"] = "regression" if regressions else "pass"
    summary = (
        f"Checked {checked} automated/measured metrics against tolerance {tolerance:g}: "
        f"{len(regressions)} regression(s), {len(improvements)} improvement(s), "
        f"{unchanged} unchanged."
    )
    if human_regressions:
        summary += f" {len(human_regressions)} human-rated regression(s) reported separately."
    return RegressionReport(
        baseline_run_id=baseline.run.run_id,
        candidate_run_id=candidate.run.run_id,
        compatible=comparison.compatible,
        status=status,
        tolerance=tolerance,
        regressions=regressions,
        improvements=improvements,
        checked_metrics=checked,
        unchanged_metrics=unchanged,
        human_regressions=human_regressions,
        warnings=comparison.warnings,
        summary=summary,
    )


def export_csv(report: BenchmarkReport) -> str:
    buffer = io.StringIO()
    fieldnames = [
        "run_id",
        "model_id",
        "dataset_sha256",
        "item_id",
        "category",
        "prompt",
        "response",
        "error",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "tokens_per_second",
        "process_rss_mb_before",
        "process_rss_mb_after",
        "gpu_vram_used_mb_before",
        "gpu_vram_used_mb_after",
        "metric",
        "metric_source",
        "metric_value",
        "metric_unit",
        "metric_passed",
        "human_reviewer",
        "human_score",
        "human_notes",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    dataset_digest = ";".join(
        f"{ref.dataset_id}@{ref.version}:{ref.sha256}" for ref in report.run.datasets
    )
    for item in report.items:
        human_by_reviewer = {
            evaluation.reviewer: evaluation for evaluation in item.human_evaluations
        }
        base_row: dict[str, Any] = {
            "run_id": report.run.run_id,
            "model_id": report.run.model_id or "",
            "dataset_sha256": dataset_digest,
            "item_id": item.item_id,
            "category": item.category,
            "prompt": item.prompt,
            "response": item.response or "",
            "error": item.error or "",
            "latency_ms": item.latency_ms if item.latency_ms is not None else "",
            "prompt_tokens": item.prompt_tokens if item.prompt_tokens is not None else "",
            "completion_tokens": (
                item.completion_tokens if item.completion_tokens is not None else ""
            ),
            "tokens_per_second": (
                item.tokens_per_second if item.tokens_per_second is not None else ""
            ),
            "process_rss_mb_before": (
                item.process_rss_mb_before if item.process_rss_mb_before is not None else ""
            ),
            "process_rss_mb_after": (
                item.process_rss_mb_after if item.process_rss_mb_after is not None else ""
            ),
            "gpu_vram_used_mb_before": (
                item.gpu_vram_used_mb_before if item.gpu_vram_used_mb_before is not None else ""
            ),
            "gpu_vram_used_mb_after": (
                item.gpu_vram_used_mb_after if item.gpu_vram_used_mb_after is not None else ""
            ),
            "human_reviewer": ";".join(sorted(human_by_reviewer)),
            "human_score": (
                next(
                    (
                        evaluation.score
                        for evaluation in human_by_reviewer.values()
                        if evaluation.score is not None
                    ),
                    "",
                )
                if human_by_reviewer
                else ""
            ),
            "human_notes": " | ".join(
                evaluation.notes for evaluation in human_by_reviewer.values() if evaluation.notes
            ),
        }
        if item.automated_scores:
            for score in item.automated_scores:
                row = dict(base_row)
                row.update(
                    {
                        "metric": score.name,
                        "metric_source": score.source,
                        "metric_value": score.value,
                        "metric_unit": score.unit,
                        "metric_passed": (
                            "" if score.passed is None else ("true" if score.passed else "false")
                        ),
                    }
                )
                writer.writerow(row)
        else:
            row = dict(base_row)
            row.update(
                {
                    "metric": "",
                    "metric_source": "",
                    "metric_value": "",
                    "metric_unit": "",
                    "metric_passed": "",
                }
            )
            writer.writerow(row)
    return buffer.getvalue()


def export_json(report: BenchmarkReport) -> str:
    return json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)
