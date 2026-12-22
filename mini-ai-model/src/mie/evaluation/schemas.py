"""Typed models for evaluation datasets, runs, scores, reports and comparison.

Automated heuristic scores and measurements are kept structurally separate from
human evaluation: an automated score can never populate a human field and vice
versa. Every score carries its ``source`` label so exported results stay honest.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

EvaluationCategory = Literal[
    "answer_relevance",
    "instruction_following",
    "factual_consistency",
    "hallucination",
    "rag_retrieval",
    "context_retention",
    "reasoning",
    "agent_reliability",
    "performance",
]
ScoreSource = Literal["automated_heuristic", "measured", "human"]
RunStatus = Literal["planned", "queued", "running", "completed", "failed"]

CATEGORIES: tuple[str, ...] = (
    "answer_relevance",
    "instruction_following",
    "factual_consistency",
    "hallucination",
    "rag_retrieval",
    "context_retention",
    "reasoning",
    "agent_reliability",
    "performance",
)
MODEL_CATEGORIES: frozenset[str] = frozenset(
    {
        "answer_relevance",
        "instruction_following",
        "factual_consistency",
        "hallucination",
        "rag_retrieval",
        "context_retention",
        "reasoning",
    }
)
MAX_OWNER_LENGTH = 128


def validate_owner_id(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("owner_id must be a string")
    owner = value.strip()
    if not owner:
        raise ValueError("owner_id must not be empty")
    if len(owner) > MAX_OWNER_LENGTH:
        raise ValueError(f"owner_id must be at most {MAX_OWNER_LENGTH} characters")
    return owner


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class AutomatedScore(BaseModel):
    """One automated heuristic or measured metric for a single item."""

    name: str
    category: str
    source: ScoreSource = "automated_heuristic"
    value: float
    unit: str = "score"
    higher_is_better: bool = True
    passed: bool | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class HumanEvaluation(BaseModel):
    """A human reviewer's judgement; never merged into automated scores."""

    run_id: str | None = None
    item_id: str
    reviewer: str = Field(min_length=1, max_length=128)
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    rubric_scores: dict[str, float] = Field(default_factory=dict)
    notes: str | None = Field(default=None, max_length=4000)
    updated_at: str = Field(default_factory=utc_now)

    @field_validator("reviewer")
    @classmethod
    def _strip_reviewer(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("reviewer must not be empty")
        return cleaned


class HumanEvaluationRequest(BaseModel):
    reviewer: str = Field(min_length=1, max_length=128)
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    rubric_scores: dict[str, float] = Field(default_factory=dict)
    notes: str | None = Field(default=None, max_length=4000)


class EvaluationItem(BaseModel):
    """A single evaluation task. Category-specific fields are optional."""

    item_id: str = Field(min_length=1, max_length=128)
    category: EvaluationCategory
    prompt: str = Field(min_length=1, max_length=20_000)
    system_prompt: str | None = Field(default=None, max_length=8_000)
    reference_answer: str | None = None
    accepted_answers: list[str] = Field(default_factory=list)
    required_facts: list[list[str]] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)
    turns: list[str] = Field(default_factory=list)
    facts_to_retain: list[list[str]] = Field(default_factory=list)
    numeric_answer: float | None = None
    numeric_tolerance: float = Field(default=0.0, ge=0.0)
    keywords: list[str] = Field(default_factory=list)
    reference_text: str | None = None
    unanswerable: bool = False
    expected_documents: list[str] = Field(default_factory=list)
    expected_passages: list[list[str]] = Field(default_factory=list)
    tool_name: str | None = None
    tool_arguments: dict[str, Any] = Field(default_factory=dict)
    expect_tool_ok: bool = True
    expect_tool_output: dict[str, Any] = Field(default_factory=dict)
    expect_error_code: str | None = None
    human_rubric: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _category_requirements(self) -> EvaluationItem:
        if self.category == "context_retention":
            if len(self.turns) < 2 and not self.prompt:
                raise ValueError("context_retention items need at least two turns")
            if not self.turns:
                self.turns = [self.prompt]
        if self.category == "agent_reliability" and not self.tool_name:
            raise ValueError("agent_reliability items need a tool_name")
        return self


class EvaluationDataset(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=200)
    version: str = Field(min_length=1, max_length=64)
    description: str = ""
    licence: str = "CC0-1.0"
    source: str = "mie-builtin"
    corpus_files: list[str] = Field(default_factory=list)
    items: list[EvaluationItem] = Field(min_length=1)
    sha256: str | None = None
    owner_id: str | None = None
    builtin: bool = False
    created_at: str = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _unique_items(self) -> EvaluationDataset:
        ids = [item.item_id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("item_id values must be unique within a dataset")
        return self


class DatasetRegistrationRequest(BaseModel):
    owner_id: str
    dataset_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=200)
    version: str = Field(min_length=1, max_length=64)
    description: str = ""
    licence: str = ""
    source: str = ""
    items: list[EvaluationItem] = Field(min_length=1)


class DatasetRef(BaseModel):
    dataset_id: str
    name: str
    version: str
    sha256: str
    item_count: int = Field(ge=0)
    licence: str = ""
    source: str = ""


class DatasetSummary(BaseModel):
    dataset_id: str
    name: str
    version: str
    description: str = ""
    licence: str = ""
    source: str = ""
    category: str = "mixed"
    item_count: int = Field(ge=0)
    categories: list[str] = Field(default_factory=list)
    sha256: str
    builtin: bool = False
    owner_id: str | None = None


class EvaluationRunSettings(BaseModel):
    max_tokens: int = Field(default=160, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    seed: int = Field(default=42, ge=-1)
    rag_top_k: int = Field(default=3, ge=1, le=20)
    load_model: bool = True
    max_context_tokens: int = Field(default=2048, ge=256, le=32_768)


class EvaluationRunRequest(BaseModel):
    owner_id: str
    model_id: str | None = None
    dataset_ids: list[str] | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    seed: int | None = None
    rag_top_k: int = Field(default=3, ge=1, le=20)
    load_model: bool = True
    max_context_tokens: int = Field(default=2048, ge=256, le=32_768)
    notes: str | None = Field(default=None, max_length=2000)

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)

    @field_validator("dataset_ids")
    @classmethod
    def _clean_datasets(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        for raw in value:
            item = raw.strip()
            if item and item not in cleaned:
                cleaned.append(item)
        if not cleaned:
            raise ValueError("dataset_ids must contain at least one dataset id")
        return cleaned


class MetricAggregate(BaseModel):
    category: str
    metric: str
    source: ScoreSource
    unit: str
    higher_is_better: bool
    count: int = Field(ge=1)
    mean: float
    min: float
    max: float


class CategorySummary(BaseModel):
    category: str
    items_total: int = Field(ge=0)
    items_completed: int = Field(ge=0)
    items_failed: int = Field(ge=0)
    metrics: list[MetricAggregate] = Field(default_factory=list)


class PerformanceSummary(BaseModel):
    calls_measured: int = Field(default=0, ge=0)
    latency_ms_mean: float | None = None
    latency_ms_p50: float | None = None
    latency_ms_p95: float | None = None
    latency_ms_min: float | None = None
    latency_ms_max: float | None = None
    tokens_per_second_mean: float | None = None
    tokens_per_second_samples: int = Field(default=0, ge=0)
    prompt_tokens_total: int = Field(default=0, ge=0)
    completion_tokens_total: int = Field(default=0, ge=0)
    process_rss_mb_before: float | None = None
    process_rss_mb_after: float | None = None
    process_rss_mb_peak: float | None = None
    process_rss_mb_delta: float | None = None
    system_available_mb_before: float | None = None
    system_available_mb_after: float | None = None
    gpu_name: str | None = None
    gpu_available: bool = False
    gpu_vram_used_mb_before: float | None = None
    gpu_vram_used_mb_after: float | None = None
    gpu_vram_used_mb_peak: float | None = None
    gpu_vram_delta_mb: float | None = None
    notes: list[str] = Field(default_factory=list)


class HumanSummary(BaseModel):
    evaluated_items: int = Field(default=0, ge=0)
    mean_score: float | None = None
    reviewer_count: int = Field(default=0, ge=0)
    reviewers: list[str] = Field(default_factory=list)
    note: str = (
        "Human evaluation is collected separately from automated heuristic scores "
        "and is never merged into automated metrics."
    )


class RunSummary(BaseModel):
    categories: list[CategorySummary] = Field(default_factory=list)
    performance: PerformanceSummary = Field(default_factory=PerformanceSummary)
    human_evaluation: HumanSummary = Field(default_factory=HumanSummary)
    limitations: list[str] = Field(default_factory=list)
    repeatability: dict[str, Any] = Field(default_factory=dict)


class ItemResult(BaseModel):
    run_id: str
    item_id: str
    category: str
    prompt: str
    response: str | None = None
    error: str | None = None
    automated_scores: list[AutomatedScore] = Field(default_factory=list)
    human_evaluations: list[HumanEvaluation] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    tokens_per_second: float | None = Field(default=None, ge=0)
    usage_source: str | None = None
    finish_reason: str | None = None
    process_rss_mb_before: float | None = None
    process_rss_mb_after: float | None = None
    process_rss_mb_peak: float | None = None
    gpu_vram_used_mb_before: float | None = None
    gpu_vram_used_mb_after: float | None = None
    gpu_vram_used_mb_peak: float | None = None
    trace: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now)


class EvaluationRun(BaseModel):
    run_id: str
    owner_id: str
    status: RunStatus
    model_id: str | None = None
    requested_model_id: str | None = None
    datasets: list[DatasetRef] = Field(default_factory=list)
    settings: EvaluationRunSettings
    notes: str | None = None
    created_at: str = Field(default_factory=utc_now)
    started_at: str | None = None
    completed_at: str | None = None
    error: str | None = None
    item_count: int = Field(default=0, ge=0)
    completed_items: int = Field(default=0, ge=0)
    failed_items: int = Field(default=0, ge=0)
    summary: RunSummary | None = None
    environment: dict[str, Any] = Field(default_factory=dict)


class BenchmarkReport(BaseModel):
    run: EvaluationRun
    items: list[ItemResult] = Field(default_factory=list)
    human_evaluation: HumanSummary = Field(default_factory=HumanSummary)
    limitations: list[str] = Field(default_factory=list)
    repeatability: dict[str, Any] = Field(default_factory=dict)
    generated_at: str = Field(default_factory=utc_now)


class MetricComparison(BaseModel):
    category: str
    metric: str
    source: ScoreSource
    higher_is_better: bool
    baseline: float
    candidate: float
    delta: float
    winner: Literal["baseline", "candidate", "tie"]
    applicable: bool = True


class PerformanceComparison(BaseModel):
    metric: str
    baseline: float | None = None
    candidate: float | None = None
    delta: float | None = None
    higher_is_better: bool = True


class RunComparison(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    baseline_model_id: str | None = None
    candidate_model_id: str | None = None
    compatible: bool
    warnings: list[str] = Field(default_factory=list)
    metrics: list[MetricComparison] = Field(default_factory=list)
    performance: list[PerformanceComparison] = Field(default_factory=list)
    human_metrics: list[MetricComparison] = Field(default_factory=list)
    summary: str


class RegressionFinding(BaseModel):
    category: str
    metric: str
    source: ScoreSource
    baseline: float
    candidate: float
    delta: float
    threshold: float
    higher_is_better: bool
    severity: float = Field(ge=0.0)


class RegressionReport(BaseModel):
    baseline_run_id: str | None = None
    candidate_run_id: str
    compatible: bool = True
    status: Literal["pass", "regression", "no_baseline"]
    tolerance: float = Field(gt=0.0)
    regressions: list[RegressionFinding] = Field(default_factory=list)
    improvements: list[RegressionFinding] = Field(default_factory=list)
    checked_metrics: int = Field(default=0, ge=0)
    unchanged_metrics: int = Field(default=0, ge=0)
    human_regressions: list[RegressionFinding] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    summary: str


class ExportResult(BaseModel):
    run_id: str
    format: Literal["json", "csv"]
    filename: str
    media_type: str
    size_bytes: int = Field(ge=0)
    path: str


class EvaluationStatus(BaseModel):
    default_model_id: str
    loaded_model: str | None = None
    backend_available: bool | None = None
    backend_reason: str | None = None
    dataset_count: int = Field(ge=0)
    run_count: int = Field(ge=0)
    storage_path: str
