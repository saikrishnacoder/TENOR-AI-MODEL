"""HTTP tests for the training laboratory routes."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from mie.api.app import create_app
from tests.conftest import make_settings

OWNER = "alice"
OTHER = "bob"
SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "training" / "support_tickets.jsonl"


def _upload_dataset(client: TestClient, owner: str = OWNER, headers: dict | None = None) -> dict:
    response = client.post(
        "/api/v1/training/datasets",
        data={
            "owner_id": owner,
            "name": "Support tickets",
            "licence": "MIT",
            "source": "MIE examples/training/support_tickets.jsonl",
            "description": "Synthetic demo data",
        },
        files={"file": ("support_tickets.jsonl", SAMPLE.read_bytes(), "application/jsonl")},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json()


def _tiny_payload(dataset_id: str, **config_overrides) -> dict:
    config = {
        "base_model_id": "mie-tiny-lm-v1",
        "technique": "lora",
        "lora_rank": 2,
        "lora_alpha": 8.0,
        "learning_rate": 0.5,
        "epochs": 2,
        "batch_size": 8,
        "max_seq_length": 128,
        "max_steps": 20,
        "checkpoint_every": 10,
        "seed": 42,
    }
    config.update(config_overrides)
    return {"owner_id": OWNER, "name": "Tiny API run", "dataset_id": dataset_id, "config": config}


def test_status_base_models_and_compatibility(client: TestClient) -> None:
    status = client.get("/api/v1/training/status")
    assert status.status_code == 200, status.text
    body = status.json()
    assert {item["model_id"] for item in body["base_models"]} == {
        "mie-tiny-lm-v1",
        "hf-qwen2.5-0.5b-instruct",
        "hf-qwen2.5-1.5b-instruct",
    }
    assert "optional_runtime" in body
    assert body["training_directory"]

    bases = client.get("/api/v1/training/base-models")
    assert bases.status_code == 200
    assert len(bases.json()) == 3

    tiny = client.post(
        "/api/v1/training/compatibility",
        json={"base_model_id": "mie-tiny-lm-v1", "technique": "lora"},
    )
    assert tiny.status_code == 200, tiny.text
    assert tiny.json()["compatible"] is True
    assert any("not a language model" in warning for warning in tiny.json()["warnings"])

    qlora = client.post(
        "/api/v1/training/compatibility",
        json={
            "base_model_id": "hf-qwen2.5-0.5b-instruct",
            "technique": "qlora",
            "epochs": 1,
            "max_steps": 2,
        },
    )
    assert qlora.status_code == 200, qlora.text
    qlora_body = qlora.json()
    assert qlora_body["compatible"] is False
    assert qlora_body["blocking_reasons"]
    assert "mie-tiny-lm-v1" in qlora_body["safe_alternative"]
    assert qlora_body["required_vram_mb"] > 0

    invalid = client.post(
        "/api/v1/training/compatibility",
        json={"base_model_id": "mie-tiny-lm-v1", "technique": "full", "epochs": 0},
    )
    assert invalid.status_code == 422


def test_dataset_upload_preview_isolation_and_validation_errors(client: TestClient) -> None:
    dataset = _upload_dataset(client)
    dataset_id = dataset["dataset_id"]
    assert dataset["status"] == "valid"
    assert dataset["validation"]["record_count"] == 8

    listed = client.get("/api/v1/training/datasets", params={"owner_id": OWNER})
    assert listed.status_code == 200
    assert listed.json()["total"] == 1

    fetched = client.get(f"/api/v1/training/datasets/{dataset_id}", params={"owner_id": OWNER})
    assert fetched.status_code == 200
    assert fetched.json()["licence"] == "MIT"

    validated = client.post(
        f"/api/v1/training/datasets/{dataset_id}/validate", params={"owner_id": OWNER}
    )
    assert validated.status_code == 200
    assert validated.json()["validation"]["valid"] is True

    preview = client.get(
        f"/api/v1/training/datasets/{dataset_id}/preview",
        params={"owner_id": OWNER, "limit": 2, "style": "plain"},
    )
    assert preview.status_code == 200, preview.text
    preview_body = preview.json()
    assert preview_body["total_examples"] == 8
    assert len(preview_body["examples"]) == 2
    assert "### Instruction:" not in preview_body["examples"][0]["text"]

    bad_preview = client.get(
        f"/api/v1/training/datasets/{dataset_id}/preview",
        params={"owner_id": OWNER, "style": "html"},
    )
    assert bad_preview.status_code == 422

    hidden = client.get(f"/api/v1/training/datasets/{dataset_id}", params={"owner_id": OTHER})
    assert hidden.status_code == 404
    assert hidden.json()["error"]["code"] == "training_dataset_not_found"

    bad = client.post(
        "/api/v1/training/datasets",
        data={"owner_id": OWNER, "name": "Bad", "licence": "MIT", "source": "test"},
        files={"file": ("bad.jsonl", b"{not valid json}\n", "application/jsonl")},
    )
    assert bad.status_code == 422
    error = bad.json()["error"]
    assert error["code"] == "training_dataset_error"
    assert "invalid JSON" in str(error["details"]["errors"])

    unsupported = client.post(
        "/api/v1/training/datasets",
        data={"owner_id": OWNER, "name": "Bad", "licence": "MIT", "source": "test"},
        files={"file": ("weights.bin", b"\x00\x01", "application/octet-stream")},
    )
    assert unsupported.status_code == 422
    assert unsupported.json()["error"]["code"] == "training_dataset_error"


def test_production_training_rights_are_bound_to_owner_and_content(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, environment="production")
    with TestClient(create_app(settings)) as client:
        auth = {"Authorization": "Bearer " + client.app.state.token}
        dataset = _upload_dataset(client, headers=auth)
        assert dataset["rights_confirmed_at"] is None
        ds = dataset["dataset_id"]
        rights = f"/api/v1/training/datasets/{ds}/rights"
        grant = dict(
            owner_id=OWNER, content_sha256=dataset["content_sha256"], rights_confirmed=True
        )
        run = client.post("/api/v1/training/runs", json=_tiny_payload(ds), headers=auth).json()
        url = f"/api/v1/training/runs/{run['run_id']}"
        params = {"owner_id": OWNER, "wait": "true"}
        assert client.post(url + "/start", params=params, headers=auth).status_code == 409
        assert (
            client.put(rights, json={**grant, "owner_id": OTHER}, headers=auth).status_code == 404
        )
        assert (
            client.put(rights, json={**grant, "content_sha256": "0" * 64}, headers=auth).status_code
            == 409
        )
        assert client.put(rights, json=grant, headers=auth).json()["rights_confirmed_at"]
        assert (
            client.post(url + "/start", params=params, headers=auth).json()["status"]
            == "completed"
        )
        export = client.post(url + "/export", json={"owner_id": OWNER}, headers=auth).json()
        download = url + "/export/" + export["filename"]
        assert client.get(download, params=params, headers=auth).status_code == 200
        revoked = client.put(rights, json={**grant, "rights_confirmed": False}, headers=auth)
        assert revoked.json()["rights_confirmed_at"] is None
        assert (
            client.post(url + "/export", json={"owner_id": OWNER}, headers=auth).status_code == 409
        )
        assert client.get(download, params=params, headers=auth).status_code == 409


def test_plan_start_inspect_compare_export_and_download(client: TestClient) -> None:
    dataset = _upload_dataset(client)
    created = client.post("/api/v1/training/runs", json=_tiny_payload(dataset["dataset_id"]))
    assert created.status_code == 201, created.text
    planned = created.json()
    run_id = planned["run_id"]
    assert planned["status"] == "planned"
    assert planned["metrics"] is None
    assert planned["hardware"]["compatible"] is True
    assert planned["dataset_licence"] == "MIT"
    assert planned["base_model_licence"] == "Apache-2.0"

    runs = client.get("/api/v1/training/runs", params={"owner_id": OWNER})
    assert runs.status_code == 200
    assert runs.json()["total"] == 1

    hidden = client.get(f"/api/v1/training/runs/{run_id}", params={"owner_id": OTHER})
    assert hidden.status_code == 404
    assert hidden.json()["error"]["code"] == "training_run_not_found"

    started = client.post(
        f"/api/v1/training/runs/{run_id}/start", params={"owner_id": OWNER, "wait": "true"}
    )
    assert started.status_code == 202, started.text
    finished = started.json()
    assert finished["status"] == "completed"
    assert finished["metrics"]["val_loss"] < finished["metrics"]["base_val_loss"]
    assert finished["progress"]["percent"] == 100.0

    fetched = client.get(f"/api/v1/training/runs/{run_id}", params={"owner_id": OWNER})
    assert fetched.status_code == 200
    assert fetched.json()["status"] == "completed"

    checkpoints = client.get(
        f"/api/v1/training/runs/{run_id}/checkpoints", params={"owner_id": OWNER}
    )
    assert checkpoints.status_code == 200, checkpoints.text
    checkpoint_body = checkpoints.json()
    assert [item["step"] for item in checkpoint_body["items"]] == [10, 20]
    assert checkpoint_body["best_step"] in {10, 20}

    logs = client.get(f"/api/v1/training/runs/{run_id}/logs", params={"owner_id": OWNER})
    assert logs.status_code == 200, logs.text
    assert any("Run completed" in item["message"] for item in logs.json()["items"])
    hidden_logs = client.get(f"/api/v1/training/runs/{run_id}/logs", params={"owner_id": OTHER})
    assert hidden_logs.status_code == 404

    compare = client.post("/api/v1/training/compare", json={"owner_id": OWNER, "run_ids": [run_id]})
    assert compare.status_code == 200, compare.text
    comparison = compare.json()
    assert comparison["comparable"] is True
    assert comparison["best_run_id"] == run_id
    assert comparison["rows"][0]["val_loss"] < comparison["rows"][0]["base_val_loss"]

    duplicate_ids = client.post(
        "/api/v1/training/compare", json={"owner_id": OWNER, "run_ids": [run_id, run_id]}
    )
    assert duplicate_ids.status_code == 422

    exported = client.post(
        f"/api/v1/training/runs/{run_id}/export",
        json={"owner_id": OWNER, "checkpoint_step": checkpoint_body["best_step"]},
    )
    assert exported.status_code == 200, exported.text
    export = exported.json()
    assert export["base_model_licence"] == "Apache-2.0"
    assert export["dataset_licence"] == "MIT"
    assert export["size_bytes"] > 0

    download = client.get(
        f"/api/v1/training/runs/{run_id}/export/{export['filename']}",
        params={"owner_id": OWNER},
    )
    assert download.status_code == 200, download.text
    assert download.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        assert "metadata.json" in archive.namelist()
        assert "adapter.json" in archive.namelist()

    wrong_owner = client.get(
        f"/api/v1/training/runs/{run_id}/export/{export['filename']}",
        params={"owner_id": OTHER},
    )
    assert wrong_owner.status_code == 404
    traversal = client.get(
        f"/api/v1/training/runs/{run_id}/export/..%2Fsecret.zip",
        params={"owner_id": OWNER},
    )
    assert traversal.status_code == 404


def test_background_start_returns_queued_and_finishes(client: TestClient) -> None:
    dataset = _upload_dataset(client)
    created = client.post("/api/v1/training/runs", json=_tiny_payload(dataset["dataset_id"]))
    run_id = created.json()["run_id"]
    started = client.post(f"/api/v1/training/runs/{run_id}/start", params={"owner_id": OWNER})
    assert started.status_code == 202, started.text
    assert started.json()["status"] == "queued"
    # TestClient waits for background tasks before returning, so the follow-up read is final.
    after = client.get(f"/api/v1/training/runs/{run_id}", params={"owner_id": OWNER})
    assert after.status_code == 200
    assert after.json()["status"] == "completed"


def test_incompatible_run_returns_409_with_safe_alternative(client: TestClient) -> None:
    dataset = _upload_dataset(client)
    payload = {
        "owner_id": OWNER,
        "name": "QLoRA on CPU",
        "dataset_id": dataset["dataset_id"],
        "config": {
            "base_model_id": "hf-qwen2.5-0.5b-instruct",
            "technique": "qlora",
            "epochs": 1,
            "max_steps": 2,
            "max_seq_length": 64,
        },
    }
    created = client.post("/api/v1/training/runs", json=payload)
    assert created.status_code == 201, created.text
    run = created.json()
    assert run["status"] == "planned"
    assert run["hardware"]["compatible"] is False
    assert run["hardware"]["blocking_reasons"]

    started = client.post(
        f"/api/v1/training/runs/{run['run_id']}/start",
        params={"owner_id": OWNER, "wait": "true"},
    )
    assert started.status_code == 409, started.text
    error = started.json()["error"]
    assert error["code"] == "training_incompatible"
    assert error["details"]["blocking_reasons"]
    assert "mie-tiny-lm-v1" in error["details"]["safe_alternative"]

    still = client.get(f"/api/v1/training/runs/{run['run_id']}", params={"owner_id": OWNER})
    assert still.json()["status"] == "planned"
