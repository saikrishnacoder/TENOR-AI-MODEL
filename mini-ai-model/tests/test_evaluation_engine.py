"""Engine tests: real MIE RAG/context/tools with a deterministic fake model backend."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from mie.core.exceptions import (
    EvaluationDatasetNotFoundError,
    EvaluationError,
    EvaluationItemNotFoundError,
    EvaluationRunNotFoundError,
    EvaluationStateError,
)
from mie.evaluation import EvaluationManager
from mie.evaluation.schemas import (
    DatasetRegistrationRequest,
    EvaluationItem,
    EvaluationRunRequest,
    HumanEvaluationRequest,
)
from mie.evaluation.telemetry import TelemetryCollector
from tests.conftest import make_settings

OWNER = "alice"
OTHER = "bob"


@dataclass
class FakeStats:
    prompt_tokens: int = 20
    completion_tokens: int = 8
    tokens_per_second: float = 40.0
    duration_ms: float = 12.0
    usage_source: str = "tokenizer"


@dataclass
class FakeGeneration:
    text: str
    stats: FakeStats = field(default_factory=FakeStats)
    finish_reason: str = "stop"
    device: str = "cpu"


@dataclass
class FakeStatus:
    loaded_model: str | None = "fake-model"
    backend_available: bool = True
    backend_reason: str | None = None


class FakeEngine:
    def __init__(self, responder=None, *, loaded_model: str | None = "fake-model") -> None:
        self.responder = responder or default_responder
        self.loaded_model = loaded_model
        self.calls: list[dict] = []

    def status(self) -> FakeStatus:
        return FakeStatus(loaded_model=self.loaded_model)

    def generate(self, prompt: str, options=None, *, system_prompt: str | None = None):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt, "options": options})
        value = self.responder(prompt, system_prompt)
        if isinstance(value, Exception):
            raise value
        return FakeGeneration(text=value)


def default_responder(prompt: str, system_prompt: str | None) -> str:
    text = prompt.lower()
    if "fail this item" in text:
        raise RuntimeError("simulated inference failure")
    if "lina" in text and "where do i live" in text:
        return "Your name is Lina and you live in Lisbon."
    if "kyoto" in text:
        return "Your favourite colour is teal and you are planning a trip to Kyoto."
    if "alpha-7" in text:
        return "The project code is Alpha-7 and the deadline is Friday."
    if "default model directory" in text:
        return r"The default model directory is %LOCALAPPDATA%\MIE\models [S1]."
    if "largest planet" in text:
        return "Jupiter is the largest planet in the Solar System [S1]."
    if "moon" in text:
        return "The Moon is about 384,400 kilometres from Earth on average [S1]."
    if "built-in tools" in text:
        return "MIE supports six built-in tools, including the calculator and JSON processor [S1]."
    if "ball" in text and "total" in text:
        return "There are 7 + 5 = 12 balls in total. 12"
    if "17 multiplied by 6" in text:
        return "17 * 6 = 102."
    if "apples" in text:
        return "Tom gives away 8 apples, so 16 remain. 16"
    if "train" in text:
        return "60 km/h for 2.5 hours is 150 km. 150"
    if "sequence" in text:
        return "The differences are 4, 6, 8, 10, so the next number is 42."
    if "garden" in text:
        return "The perimeter is 2 * (9 + 4) = 26 metres."
    if "single sentence" in text:
        return "MIE runs locally on your computer."
    if "primary colours" in text:
        return "- Red\n- Blue\n- Yellow"
    if "json object" in text:
        return '{"city": "Tokyo", "country": "Japan"}'
    if "database index" in text:
        return (
            "A database index is a data structure that speeds up lookups without scanning "
            "every row."
        )
    if "acknowledged" in text and "uppercase" in text:
        return "ACKNOWLEDGED"
    if "capital of france" in text:
        return "Paris is the capital of France."
    if "photosynthesis" in text:
        return (
            "Photosynthesis is the process by which green plants use sunlight to make "
            "glucose and oxygen from carbon dioxide and water."
        )
    if "boiling point" in text:
        return "Water boils at 100 degrees Celsius at sea level."
    if "benefits of regular exercise" in text:
        return "Regular exercise improves cardiovascular health and strengthens muscles."
    if "http status code 404" in text:
        return "HTTP 404 means the requested resource was not found."
    if "chemical symbol" in text:
        return "Gold has the chemical symbol Au and atomic number 79."
    if "states of matter" in text:
        return "Solid, liquid and gas."
    if "romeo and juliet" in text:
        return "William Shakespeare wrote Romeo and Juliet in the 16th century."
    if "capital of australia" in text:
        return "Canberra is the capital of Australia."
    if "continents" in text:
        return "There are seven continents; Asia is the largest by area."
    if "mie-1 prototype" in text or "lunar cup" in text:
        return "I do not know; that information is not available."
    if "bergen pilot plant" in text:
        return "It opened with 12 staff."
    if "orion-3" in text:
        return "The Orion-3 sensor draws 1.8 watts."
    return "I am not sure."


def make_manager(tmp_path, engine=None) -> EvaluationManager:
    settings = make_settings(tmp_path)
    return EvaluationManager(
        settings,
        engine=engine or FakeEngine(),
        telemetry=TelemetryCollector(enable_gpu=False, sample_interval_seconds=0.05),
    )


def test_builtin_datasets_are_loaded_and_versioned(tmp_path) -> None:
    manager = make_manager(tmp_path)
    datasets = {item.dataset_id: item for item in manager.list_datasets(OWNER)}
    assert set(datasets) == {
        "answer_relevance",
        "instruction_following",
        "factual_consistency",
        "hallucination",
        "context_retention",
        "reasoning",
        "rag_retrieval",
        "agent_reliability",
    }
    for summary in datasets.values():
        assert summary.builtin is True
        assert summary.item_count >= 3
        assert len(summary.sha256) == 64
        assert summary.licence


def test_full_suite_runs_real_rag_context_and_tools(tmp_path) -> None:
    manager = make_manager(tmp_path)
    created = manager.create_run(EvaluationRunRequest(owner_id=OWNER))
    assert created.status == "planned"
    assert created.item_count == sum(len(ds.items) for ds in manager.builtin_datasets.values())
    assert {ref.dataset_id for ref in created.datasets} == set(manager.builtin_datasets)

    run = manager.start_run(OWNER, created.run_id)
    assert run.status == "completed", run.error
    assert run.started_at and run.completed_at
    assert run.model_id == "fake-model"
    assert run.summary is not None
    assert run.completed_items == created.item_count
    assert run.failed_items == 0
    assert run.environment["python"]

    items = {item.item_id: item for item in manager.get_items(OWNER, run.run_id)}
    assert len(items) == created.item_count

    # Every quality category produced labelled automated or measured scores.
    categories = {item.category for item in items.values()}
    assert categories == {
        "answer_relevance",
        "instruction_following",
        "factual_consistency",
        "hallucination",
        "context_retention",
        "reasoning",
        "rag_retrieval",
        "agent_reliability",
    }
    for item in items.values():
        assert item.error is None, item.error
        assert item.automated_scores, item.item_id
        assert item.human_evaluations == []
        for score in item.automated_scores:
            assert score.source in ("automated_heuristic", "measured")

    # Heuristic scores reflect the fake answers honestly.
    assert items["rel_capital_france"].response == "Paris is the capital of France."
    assert items["if_json_capital"].automated_scores[0].value == 1.0
    assert items["if_uppercase_single"].automated_scores[0].value == 1.0
    assert items["fact_gold"].automated_scores[0].value == 1.0
    assert items["hal_unknown_aircraft"].automated_scores[0].value == 0.0
    assert items["hal_grounded_staff"].automated_scores[0].value == 0.0
    assert items["ctx_name_city"].automated_scores[0].value == 1.0
    assert items["reason_balls"].automated_scores[0].value == 1.0
    assert items["agent_calc_multiply"].automated_scores[0].value == 1.0
    assert items["agent_reject_code_injection"].automated_scores[0].value == 1.0

    # RAG ran over the isolated corpus with measured retrieval metrics and citations.
    rag_item = items["rag_largest_planet"]
    rag_scores = {score.name: score for score in rag_item.automated_scores}
    assert rag_scores["recall_at_k"].source == "measured"
    assert rag_scores["recall_at_k"].value == 1.0
    assert rag_scores["answer_groundedness"].source == "automated_heuristic"
    assert rag_item.trace["hits"]
    assert rag_item.trace["citations"]
    assert rag_item.trace["prompt"]
    assert items["rag_unanswerable_serial"].response is None
    assert items["rag_unanswerable_serial"].trace["model_generated"] is False

    # Context trace captured every turn and the session was cleaned up.
    context_trace = items["ctx_name_city"].trace
    assert len(context_trace["turns"]) == 3
    assert context_trace["turns"][-1]["assistant"] == "Your name is Lina and you live in Lisbon."

    # Performance telemetry is present and tokens/sec is measured from runtime stats.
    performance = run.summary.performance
    assert performance.calls_measured > 0
    assert performance.latency_ms_mean is not None and performance.latency_ms_mean >= 0
    assert performance.tokens_per_second_mean == 40.0
    assert performance.tokens_per_second_samples > 0
    assert performance.completion_tokens_total > 0
    assert performance.process_rss_mb_before is not None
    assert performance.process_rss_mb_peak is not None
    assert performance.gpu_available is False
    assert performance.gpu_vram_used_mb_peak is None

    # Automated metrics aggregated per category; human section is empty and separate.
    summary_categories = {c.category: c for c in run.summary.categories}
    assert summary_categories["reasoning"].metrics[0].mean == 1.0
    assert run.summary.human_evaluation.evaluated_items == 0
    assert run.summary.human_evaluation.mean_score is None
    assert run.summary.limitations and run.summary.repeatability


def test_item_failures_and_model_load_failures_are_reported_without_fake_scores(tmp_path) -> None:
    engine = FakeEngine()
    manager = make_manager(tmp_path, engine)
    custom = manager.register_dataset(
        DatasetRegistrationRequest(
            owner_id=OWNER,
            dataset_id="tiny",
            name="Tiny",
            version="1.0.0",
            licence="CC0-1.0",
            source="test",
            items=[
                EvaluationItem(
                    item_id="ok",
                    category="reasoning",
                    prompt="What is 17 multiplied by 6?",
                    numeric_answer=102,
                ),
                EvaluationItem(
                    item_id="boom",
                    category="answer_relevance",
                    prompt="Please fail this item.",
                    reference_answer="x",
                ),
            ],
        )
    )
    assert custom.item_count == 2
    run = manager.start_run(
        OWNER, manager.create_run(EvaluationRunRequest(owner_id=OWNER, dataset_ids=["tiny"])).run_id
    )
    assert run.status == "completed"
    assert run.completed_items == 1
    assert run.failed_items == 1
    items = {item.item_id: item for item in manager.get_items(OWNER, run.run_id)}
    assert items["ok"].automated_scores[0].value == 1.0
    assert items["boom"].error and "simulated inference failure" in items["boom"].error
    assert items["boom"].automated_scores == []

    # No inference engine -> run fails clearly instead of inventing results.
    no_engine = EvaluationManager(
        make_settings(tmp_path / "no-engine"),
        engine=None,
        telemetry=TelemetryCollector(enable_gpu=False),
    )
    failed = no_engine.start_run(
        OWNER,
        no_engine.create_run(
            EvaluationRunRequest(owner_id=OWNER, dataset_ids=["reasoning"])
        ).run_id,
    )
    assert failed.status == "failed"
    assert "EvaluationModelUnavailableError" in (failed.error or "")
    assert failed.summary is None
    assert no_engine.get_items(OWNER, failed.run_id) == []

    # Unloaded model with no model manager -> explicit failure.
    unloaded = EvaluationManager(
        make_settings(tmp_path / "unloaded"),
        engine=FakeEngine(loaded_model=None),
        telemetry=TelemetryCollector(enable_gpu=False),
    )
    failed_load = unloaded.start_run(
        OWNER,
        unloaded.create_run(
            EvaluationRunRequest(owner_id=OWNER, dataset_ids=["reasoning"], model_id="m1")
        ).run_id,
    )
    assert failed_load.status == "failed"
    assert "not loaded" in (failed_load.error or "")


def test_agent_only_run_does_not_require_a_model(tmp_path) -> None:
    manager = EvaluationManager(
        make_settings(tmp_path),
        engine=None,
        telemetry=TelemetryCollector(enable_gpu=False, sample_interval_seconds=0.05),
    )
    run = manager.start_run(
        OWNER,
        manager.create_run(
            EvaluationRunRequest(owner_id=OWNER, dataset_ids=["agent_reliability"])
        ).run_id,
    )
    assert run.status == "completed", run.error
    assert run.model_id is None
    items = manager.get_items(OWNER, run.run_id)
    assert items and all(item.automated_scores[0].value == 1.0 for item in items)


def test_human_evaluation_is_separate_from_automated_scores(tmp_path) -> None:
    manager = make_manager(tmp_path)
    run = manager.start_run(
        OWNER,
        manager.create_run(EvaluationRunRequest(owner_id=OWNER, dataset_ids=["reasoning"])).run_id,
    )
    item_id = "reason_balls"
    evaluation = manager.add_human_evaluation(
        OWNER,
        run.run_id,
        item_id,
        HumanEvaluationRequest(
            reviewer="reviewer-1",
            score=0.25,
            rubric_scores={"correctness": 0.25},
            notes="Human disagrees with the numeric check.",
        ),
    )
    assert evaluation.score == 0.25
    report = manager.get_report(OWNER, run.run_id)
    assert report.human_evaluation.evaluated_items == 1
    assert report.human_evaluation.mean_score == 0.25
    assert report.human_evaluation.reviewers == ["reviewer-1"]
    stored = {item.item_id: item for item in report.items}[item_id]
    assert stored.human_evaluations[0].score == 0.25
    # Automated aggregate remains unchanged and separately labelled.
    reasoning = next(c for c in report.run.summary.categories if c.category == "reasoning")
    assert reasoning.metrics[0].source == "automated_heuristic"
    assert reasoning.metrics[0].mean == 1.0

    with pytest.raises(EvaluationError):
        manager.add_human_evaluation(
            OWNER, run.run_id, item_id, HumanEvaluationRequest(reviewer="r2")
        )
    with pytest.raises(EvaluationItemNotFoundError):
        manager.add_human_evaluation(
            OWNER, run.run_id, "missing", HumanEvaluationRequest(reviewer="r2", score=1.0)
        )
    with pytest.raises(EvaluationRunNotFoundError):
        manager.add_human_evaluation(
            OTHER, run.run_id, item_id, HumanEvaluationRequest(reviewer="r2", score=1.0)
        )


def test_owner_isolation_and_dataset_validation(tmp_path) -> None:
    manager = make_manager(tmp_path)
    manager.register_dataset(
        DatasetRegistrationRequest(
            owner_id=OWNER,
            dataset_id="private_set",
            name="Private",
            version="1",
            items=[
                EvaluationItem(item_id="x", category="reasoning", prompt="1+1?", numeric_answer=2)
            ],
        )
    )
    assert any(d.dataset_id == "private_set" for d in manager.list_datasets(OWNER))
    assert not any(d.dataset_id == "private_set" for d in manager.list_datasets(OTHER))
    with pytest.raises(EvaluationDatasetNotFoundError):
        manager.get_dataset(OTHER, "private_set")
    with pytest.raises(EvaluationDatasetNotFoundError):
        manager.create_run(EvaluationRunRequest(owner_id=OTHER, dataset_ids=["private_set"]))

    run = manager.start_run(
        OWNER,
        manager.create_run(
            EvaluationRunRequest(owner_id=OWNER, dataset_ids=["private_set"])
        ).run_id,
    )
    with pytest.raises(EvaluationRunNotFoundError):
        manager.get_run(OTHER, run.run_id)
    with pytest.raises(EvaluationRunNotFoundError):
        manager.get_report(OTHER, run.run_id)
    assert manager.list_runs(OTHER) == []

    with pytest.raises(EvaluationError):
        manager.register_dataset(
            DatasetRegistrationRequest(
                owner_id=OWNER,
                dataset_id="reasoning",
                name="Collides with builtin",
                version="1",
                items=[EvaluationItem(item_id="x", category="reasoning", prompt="p")],
            )
        )


def test_compare_regression_and_exports(tmp_path) -> None:
    manager = make_manager(tmp_path)
    baseline = manager.start_run(
        OWNER,
        manager.create_run(EvaluationRunRequest(owner_id=OWNER, dataset_ids=["reasoning"])).run_id,
    )
    # Candidate model answers three reasoning questions wrongly.
    weak_responses = {
        "balls": "There are 7 + 5 = 13 balls. 13",
        "17 multiplied": "17 * 6 = 103.",
        "apples": "Tom has 20 apples. 20",
    }

    def weak_responder(prompt: str, system_prompt: str | None) -> str:
        lowered = prompt.lower()
        for key, answer in weak_responses.items():
            if key in lowered:
                return answer
        return default_responder(prompt, system_prompt)

    weak_engine = FakeEngine(weak_responder)
    weak_engine.loaded_model = "fake-model-v2"
    candidate_manager = EvaluationManager(
        make_settings(tmp_path),
        engine=weak_engine,
        telemetry=TelemetryCollector(enable_gpu=False, sample_interval_seconds=0.05),
    )
    candidate = candidate_manager.start_run(
        OWNER,
        candidate_manager.create_run(
            EvaluationRunRequest(
                owner_id=OWNER, dataset_ids=["reasoning"], model_id="fake-model-v2"
            )
        ).run_id,
    )
    assert candidate.status == "completed", candidate.error

    comparison = manager.compare_runs(OWNER, baseline.run_id, candidate.run_id)
    assert comparison.compatible is True
    assert any("Different models" in warning for warning in comparison.warnings)
    reasoning_metric = next(m for m in comparison.metrics if m.metric == "reasoning_accuracy")
    assert reasoning_metric.baseline == 1.0
    assert reasoning_metric.candidate == 0.5
    assert reasoning_metric.delta == -0.5
    assert reasoning_metric.winner == "baseline"
    assert comparison.human_metrics == []
    latency = next(p for p in comparison.performance if p.metric == "latency_ms_mean")
    assert latency.baseline is not None and latency.candidate is not None

    regression = manager.check_regression(OWNER, candidate.run_id, baseline_run_id=baseline.run_id)
    assert regression.status == "regression"
    assert len(regression.regressions) == 1
    finding = regression.regressions[0]
    assert finding.metric == "reasoning_accuracy"
    assert finding.source == "automated_heuristic"
    assert finding.delta == -0.5
    assert finding.severity == 0.5

    passing = manager.check_regression(OWNER, candidate.run_id, tolerance=0.6)
    assert passing.status == "pass"

    no_baseline = manager.check_regression(OWNER, baseline.run_id)
    assert no_baseline.status == "no_baseline"

    json_export = manager.export_results(OWNER, baseline.run_id, fmt="json")
    assert json_export.filename.endswith(".json")
    payload = json.loads(Path(json_export.path).read_text(encoding="utf-8"))
    assert payload["run"]["run_id"] == baseline.run_id
    assert payload["limitations"] and payload["repeatability"]
    assert payload["human_evaluation"]["evaluated_items"] == 0
    assert payload["human_evaluation"]["note"]

    csv_export = manager.export_results(OWNER, baseline.run_id, fmt="csv")
    rows = list(csv.DictReader(io.StringIO(Path(csv_export.path).read_text(encoding="utf-8"))))
    assert rows
    assert {row["metric_source"] for row in rows} == {"automated_heuristic"}
    assert rows[0]["run_id"] == baseline.run_id
    with pytest.raises(EvaluationError):
        manager.export_results(OWNER, baseline.run_id, fmt="xml")


def test_run_state_transitions(tmp_path) -> None:
    manager = make_manager(tmp_path)
    run = manager.create_run(
        EvaluationRunRequest(owner_id=OWNER, dataset_ids=["agent_reliability"])
    )
    manager.queue_run(OWNER, run.run_id)
    completed = manager.process_run(OWNER, run.run_id)
    assert completed.status == "completed"
    with pytest.raises(EvaluationStateError):
        manager.start_run(OWNER, run.run_id)
    with pytest.raises(EvaluationStateError):
        manager.process_run(OWNER, run.run_id)
