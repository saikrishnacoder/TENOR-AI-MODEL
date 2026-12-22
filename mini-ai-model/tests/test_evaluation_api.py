"""HTTP tests for the evaluation and benchmarking routes."""

from __future__ import annotations

import csv
import io
import json

from fastapi.testclient import TestClient

from mie.evaluation.telemetry import TelemetryCollector
from tests.test_evaluation_engine import FakeEngine, default_responder

OWNER = "alice"
OTHER = "bob"


def _prepare(client: TestClient, responder=default_responder) -> None:
    manager = client.app.state.evaluation
    manager.engine = FakeEngine(responder)
    manager.telemetry = TelemetryCollector(enable_gpu=False, sample_interval_seconds=0.05)


def _register_reasoning(client: TestClient, dataset_id: str = "api_reasoning") -> dict:
    response = client.post(
        "/api/v1/evaluation/datasets",
        json={
            "owner_id": OWNER,
            "dataset_id": dataset_id,
            "name": "API reasoning set",
            "version": "1.0.0",
            "licence": "CC0-1.0",
            "source": "tests",
            "items": [
                {
                    "item_id": "q1",
                    "category": "reasoning",
                    "prompt": "A box contains 7 red balls and 5 blue balls. How many balls total?",
                    "numeric_answer": 12,
                },
                {
                    "item_id": "q2",
                    "category": "reasoning",
                    "prompt": "What is 17 multiplied by 6?",
                    "numeric_answer": 102,
                },
            ],
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def _start_run(client: TestClient, dataset_ids: list[str], owner: str = OWNER) -> dict:
    created = client.post(
        "/api/v1/evaluation/runs",
        json={"owner_id": owner, "dataset_ids": dataset_ids, "seed": 42},
    )
    assert created.status_code == 201, created.text
    run = created.json()
    assert run["status"] == "planned"
    started = client.post(
        f"/api/v1/evaluation/runs/{run['run_id']}/start",
        params={"owner_id": owner, "wait": "true"},
    )
    assert started.status_code == 200, started.text
    return started.json()


def test_status_datasets_and_registration(client: TestClient) -> None:
    _prepare(client)
    status = client.get("/api/v1/evaluation/status", params={"owner_id": OWNER})
    assert status.status_code == 200, status.text
    body = status.json()
    assert body["default_model_id"] == "qwen2.5-1.5b-instruct-q4_k_m"
    assert body["dataset_count"] == 8
    assert body["run_count"] == 0
    assert body["loaded_model"] == "fake-model"

    datasets = client.get("/api/v1/evaluation/datasets", params={"owner_id": OWNER})
    assert datasets.status_code == 200
    ids = {item["dataset_id"] for item in datasets.json()}
    assert len(ids) == 8
    assert "rag_retrieval" in ids

    detail = client.get("/api/v1/evaluation/datasets/reasoning", params={"owner_id": OWNER})
    assert detail.status_code == 200, detail.text
    assert detail.json()["dataset_id"] == "reasoning"
    assert len(detail.json()["items"]) == 6

    registered = _register_reasoning(client)
    assert registered["builtin"] is False
    assert registered["item_count"] == 2
    assert registered["owner_id"] == OWNER
    assert registered["sha256"]

    # Custom dataset is visible only to its owner.
    bob_list = client.get("/api/v1/evaluation/datasets", params={"owner_id": OTHER})
    assert not any(item["dataset_id"] == "api_reasoning" for item in bob_list.json())
    bob_get = client.get("/api/v1/evaluation/datasets/api_reasoning", params={"owner_id": OTHER})
    assert bob_get.status_code == 404
    assert bob_get.json()["error"]["code"] == "evaluation_dataset_not_found"

    collision = client.post(
        "/api/v1/evaluation/datasets",
        json={
            "owner_id": OWNER,
            "dataset_id": "reasoning",
            "name": "Collision",
            "version": "1",
            "items": [{"item_id": "x", "category": "reasoning", "prompt": "p"}],
        },
    )
    assert collision.status_code == 422
    assert collision.json()["error"]["code"] == "evaluation_dataset_invalid"

    missing = client.get("/api/v1/evaluation/datasets/nope", params={"owner_id": OWNER})
    assert missing.status_code == 404


def test_run_lifecycle_report_human_eval_and_owner_isolation(client: TestClient) -> None:
    _prepare(client)
    created = client.post(
        "/api/v1/evaluation/runs",
        json={"owner_id": OWNER, "dataset_ids": ["reasoning", "agent_reliability"]},
    )
    assert created.status_code == 201, created.text
    run_id = created.json()["run_id"]

    hidden = client.get(f"/api/v1/evaluation/runs/{run_id}", params={"owner_id": OTHER})
    assert hidden.status_code == 404
    assert hidden.json()["error"]["code"] == "evaluation_run_not_found"
    hidden_start = client.post(
        f"/api/v1/evaluation/runs/{run_id}/start",
        params={"owner_id": OTHER, "wait": "true"},
    )
    assert hidden_start.status_code == 404

    # Non-waiting start runs through FastAPI background tasks (TestClient runs them before
    # returning), while the response body is the queued run.
    started = client.post(f"/api/v1/evaluation/runs/{run_id}/start", params={"owner_id": OWNER})
    assert started.status_code == 200, started.text
    assert started.json()["status"] == "queued"

    run = client.get(f"/api/v1/evaluation/runs/{run_id}", params={"owner_id": OWNER})
    assert run.status_code == 200
    run_body = run.json()
    assert run_body["status"] == "completed", run_body.get("error")
    assert run_body["summary"]["categories"]
    assert run_body["summary"]["human_evaluation"]["evaluated_items"] == 0

    again = client.post(
        f"/api/v1/evaluation/runs/{run_id}/start",
        params={"owner_id": OWNER, "wait": "true"},
    )
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "evaluation_invalid_state"

    items = client.get(f"/api/v1/evaluation/runs/{run_id}/items", params={"owner_id": OWNER})
    assert items.status_code == 200
    items_body = items.json()
    assert len(items_body) == 16
    assert all(item["automated_scores"] for item in items_body)
    by_id = {item["item_id"]: item for item in items_body}
    assert by_id["reason_multiply"]["response"]
    assert all(
        score["source"] in ("automated_heuristic", "measured")
        for item in items_body
        for score in item["automated_scores"]
    )
    assert any(
        item["category"] == "agent_reliability" and item["automated_scores"] for item in items_body
    )
    assert any(item["created_at"] for item in items_body)

    report = client.get(f"/api/v1/evaluation/runs/{run_id}/report", params={"owner_id": OWNER})
    assert report.status_code == 200
    report_body = report.json()
    assert report_body["limitations"]
    assert report_body["repeatability"]["deterministic_defaults"]["temperature"] == 0.0
    assert report_body["run"]["run_id"] == run_id
    assert report_body["human_evaluation"]["evaluated_items"] == 0

    human = client.post(
        f"/api/v1/evaluation/runs/{run_id}/items/reason_balls/human-evaluation",
        params={"owner_id": OWNER},
        json={
            "reviewer": "reviewer-1",
            "score": 0.5,
            "rubric_scores": {"correctness": 0.5},
            "notes": "Checked by hand.",
        },
    )
    assert human.status_code == 201, human.text
    assert human.json()["score"] == 0.5
    human_list = client.get(
        f"/api/v1/evaluation/runs/{run_id}/human-evaluations", params={"owner_id": OWNER}
    )
    assert human_list.status_code == 200
    assert len(human_list.json()) == 1
    human_other = client.post(
        f"/api/v1/evaluation/runs/{run_id}/items/reason_balls/human-evaluation",
        params={"owner_id": OTHER},
        json={"reviewer": "x", "score": 1.0},
    )
    assert human_other.status_code == 404
    human_missing = client.post(
        f"/api/v1/evaluation/runs/{run_id}/items/nope/human-evaluation",
        params={"owner_id": OWNER},
        json={"reviewer": "x", "score": 1.0},
    )
    assert human_missing.status_code == 404
    assert human_missing.json()["error"]["code"] == "evaluation_item_not_found"
    human_empty = client.post(
        f"/api/v1/evaluation/runs/{run_id}/items/reason_balls/human-evaluation",
        params={"owner_id": OWNER},
        json={"reviewer": "x"},
    )
    assert human_empty.status_code == 400

    report_after = client.get(
        f"/api/v1/evaluation/runs/{run_id}/report", params={"owner_id": OWNER}
    ).json()
    assert report_after["human_evaluation"]["evaluated_items"] == 1
    assert report_after["human_evaluation"]["mean_score"] == 0.5
    # Automated aggregates stay separate and unchanged.
    reasoning = next(
        c for c in report_after["run"]["summary"]["categories"] if c["category"] == "reasoning"
    )
    assert reasoning["metrics"][0]["source"] == "automated_heuristic"
    assert reasoning["metrics"][0]["mean"] == 1.0

    listed = client.get("/api/v1/evaluation/runs", params={"owner_id": OWNER})
    assert listed.status_code == 200
    assert [entry["run_id"] for entry in listed.json()] == [run_id]
    assert client.get("/api/v1/evaluation/runs", params={"owner_id": OTHER}).json() == []


def test_compare_regression_and_exports_over_http(client: TestClient) -> None:
    _prepare(client)
    _register_reasoning(client)
    baseline = _start_run(client, ["api_reasoning"])
    assert baseline["status"] == "completed", baseline.get("error")

    def weak_responder(prompt: str, system_prompt: str | None) -> str:
        lowered = prompt.lower()
        if "balls" in lowered:
            return "There are 13 balls. 13"
        if "17 multiplied" in lowered:
            return "17 * 6 = 103."
        return default_responder(prompt, system_prompt)

    _prepare(client, weak_responder)
    candidate = _start_run(client, ["api_reasoning"])
    assert candidate["status"] == "completed", candidate.get("error")

    comparison = client.get(
        "/api/v1/evaluation/compare",
        params={
            "owner_id": OWNER,
            "baseline_run_id": baseline["run_id"],
            "candidate_run_id": candidate["run_id"],
        },
    )
    assert comparison.status_code == 200, comparison.text
    comp_body = comparison.json()
    assert comp_body["compatible"] is True
    metric = next(m for m in comp_body["metrics"] if m["metric"] == "reasoning_accuracy")
    assert metric["baseline"] == 1.0
    assert metric["candidate"] == 0.0
    assert metric["winner"] == "baseline"
    assert comp_body["human_metrics"] == []

    hidden_compare = client.get(
        "/api/v1/evaluation/compare",
        params={
            "owner_id": OTHER,
            "baseline_run_id": baseline["run_id"],
            "candidate_run_id": candidate["run_id"],
        },
    )
    assert hidden_compare.status_code == 404

    regression = client.get(
        "/api/v1/evaluation/regression",
        params={
            "owner_id": OWNER,
            "candidate_run_id": candidate["run_id"],
            "baseline_run_id": baseline["run_id"],
            "tolerance": 0.05,
        },
    )
    assert regression.status_code == 200, regression.text
    reg_body = regression.json()
    assert reg_body["status"] == "regression"
    assert reg_body["regressions"][0]["metric"] == "reasoning_accuracy"
    assert reg_body["regressions"][0]["delta"] == -1.0
    auto = client.get(
        "/api/v1/evaluation/regression",
        params={"owner_id": OWNER, "candidate_run_id": candidate["run_id"], "tolerance": 1.0},
    )
    assert auto.status_code == 200
    assert auto.json()["status"] == "pass"
    assert auto.json()["baseline_run_id"] == baseline["run_id"]
    bad_tolerance = client.get(
        "/api/v1/evaluation/regression",
        params={
            "owner_id": OWNER,
            "candidate_run_id": candidate["run_id"],
            "baseline_run_id": baseline["run_id"],
            "tolerance": 0,
        },
    )
    assert bad_tolerance.status_code == 422

    export_json = client.get(
        f"/api/v1/evaluation/runs/{baseline['run_id']}/export",
        params={"owner_id": OWNER, "format": "json"},
    )
    assert export_json.status_code == 200, export_json.text
    assert export_json.headers["content-type"].startswith("application/json")
    assert "attachment" in export_json.headers["content-disposition"]
    payload = json.loads(export_json.text)
    assert payload["run"]["run_id"] == baseline["run_id"]
    assert payload["limitations"]

    export_csv = client.get(
        f"/api/v1/evaluation/runs/{baseline['run_id']}/export",
        params={"owner_id": OWNER, "format": "csv"},
    )
    assert export_csv.status_code == 200, export_csv.text
    assert export_csv.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(export_csv.text)))
    assert len(rows) == 2
    assert {row["metric"] for row in rows} == {"reasoning_accuracy"}
    assert {row["metric_source"] for row in rows} == {"automated_heuristic"}

    hidden_export = client.get(
        f"/api/v1/evaluation/runs/{baseline['run_id']}/export",
        params={"owner_id": OTHER, "format": "json"},
    )
    assert hidden_export.status_code == 404
    bad_format = client.get(
        f"/api/v1/evaluation/runs/{baseline['run_id']}/export",
        params={"owner_id": OWNER, "format": "xml"},
    )
    assert bad_format.status_code == 422
