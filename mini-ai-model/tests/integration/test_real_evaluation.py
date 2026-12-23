"""Real-model evaluation integration test: runs against installed weights.

It never downloads anything. It requires llama-cpp-python and a model from the
approved catalog installed under the configured model directory. Without them
the test skips with a reason.
"""

from __future__ import annotations

import os

import pytest

from mie.evaluation import EvaluationManager
from mie.evaluation.schemas import (
    DatasetRegistrationRequest,
    EvaluationItem,
    EvaluationRunRequest,
)
from mie.evaluation.telemetry import TelemetryCollector

pytestmark = pytest.mark.integration


def test_real_model_evaluation_run_and_report(tmp_path, loaded) -> None:
    engine, manager, model_id = loaded
    server_settings = manager.settings
    settings = server_settings.model_copy(update={"data_dir": tmp_path / "eval-data"})
    evaluation = EvaluationManager(
        settings,
        engine=engine,
        model_manager=manager,
        telemetry=TelemetryCollector(enable_gpu=False),
    )
    evaluation.register_dataset(
        DatasetRegistrationRequest(
            owner_id="integration",
            dataset_id="real_smoke",
            name="Real model smoke set",
            version="1.0.0",
            licence="CC0-1.0",
            source="tests/integration",
            items=[
                EvaluationItem(
                    item_id="balls",
                    category="reasoning",
                    prompt=(
                        "A box contains 7 red balls and 5 blue balls. How many balls in total?"
                    ),
                    numeric_answer=12,
                ),
                EvaluationItem(
                    item_id="capital",
                    category="answer_relevance",
                    prompt="What is the capital of France?",
                    reference_answer="Paris is the capital of France.",
                    keywords=["paris", "capital", "france"],
                ),
            ],
        )
    )
    run = evaluation.create_run(
        EvaluationRunRequest(
            owner_id="integration",
            model_id=model_id,
            dataset_ids=["real_smoke"],
            max_tokens=64,
            temperature=0.0,
            seed=42,
        )
    )
    completed = evaluation.start_run("integration", run.run_id)
    assert completed.status == "completed", completed.error
    assert completed.model_id == model_id
    items = evaluation.get_items("integration", completed.run_id)
    assert len(items) == 2
    assert all(item.error is None for item in items)
    assert all(item.response and item.response.strip() for item in items)
    assert all(item.automated_scores for item in items)
    assert completed.summary is not None
    performance = completed.summary.performance
    assert performance.calls_measured == 2
    assert performance.latency_ms_mean is not None
    assert performance.tokens_per_second_samples >= 0
    report = evaluation.get_report("integration", completed.run_id)
    assert report.limitations and report.repeatability
    export = evaluation.export_results("integration", completed.run_id, fmt="json")
    assert os.path.getsize(export.path) > 0
