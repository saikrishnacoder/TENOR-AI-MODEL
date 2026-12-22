"""HTTP tests for the knowledge routes: upload, management, retrieval, ask, isolation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from mie.api.app import create_app
from tests.conftest import make_settings
from tests.knowledge_fixtures import SAMPLE_FILES, SAMPLES_DIR

OWNER_A = "owner-alice"
OWNER_B = "owner-bob"
BASE = "/api/v1/knowledge"


def _upload(
    client: TestClient,
    owner_id: str,
    filename: str,
    data: bytes,
    content_type: str = "application/octet-stream",
):
    return client.post(
        f"{BASE}/documents",
        data={"owner_id": owner_id},
        files={"file": (filename, data, content_type)},
    )


def test_upload_list_get_retrieve_reindex_and_delete(client: TestClient) -> None:
    uploaded: dict[str, dict] = {}
    for filename in SAMPLE_FILES:
        response = _upload(client, OWNER_A, filename, (SAMPLES_DIR / filename).read_bytes())
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["chunks_created"] >= 1
        assert body["document"]["filename"] == filename
        assert body["document"]["owner_id"] == OWNER_A
        assert "storage_name" not in body["document"]
        uploaded[filename] = body["document"]

    listed = client.get(f"{BASE}/documents", params={"owner_id": OWNER_A})
    assert listed.status_code == 200
    assert listed.json()["count"] == len(SAMPLE_FILES)
    assert {doc["filename"] for doc in listed.json()["documents"]} == set(SAMPLE_FILES)

    warranty_id = uploaded["warranty_policy.pdf"]["document_id"]
    fetched = client.get(f"{BASE}/documents/{warranty_id}", params={"owner_id": OWNER_A})
    assert fetched.status_code == 200
    assert fetched.json()["title"] == "warranty policy"

    retrieved = client.post(
        f"{BASE}/retrieve",
        json={
            "owner_id": OWNER_A,
            "query": "What is the warranty period for the Industrial Sensor Kit?",
            "limit": 3,
        },
    )
    assert retrieved.status_code == 200, retrieved.text
    search = retrieved.json()
    assert search["found"] is True
    assert search["hits"][0]["filename"] == "warranty_policy.pdf"
    assert search["hits"][0]["source_id"] == "S1"
    assert "36-month warranty" in search["hits"][0]["text"]
    assert search["context_text"].startswith("[S1] warranty_policy.pdf")

    facts_only = client.post(
        f"{BASE}/ask",
        json={
            "owner_id": OWNER_A,
            "query": "What is the warranty period for the Industrial Sensor Kit?",
            "generate": False,
        },
    )
    assert facts_only.status_code == 200, facts_only.text
    answer = facts_only.json()
    assert answer["answer_kind"] == "retrieved_facts_only"
    assert answer["model_generated"] is False
    assert answer["model_answer"] is None
    assert answer["retrieved_facts"]
    assert answer["citations"][0]["source_id"] == "S1"
    assert answer["citations"][0]["filename"] == "warranty_policy.pdf"

    reindexed = client.post(f"{BASE}/documents/{warranty_id}/reindex", params={"owner_id": OWNER_A})
    assert reindexed.status_code == 200, reindexed.text
    assert reindexed.json()["document"]["document_id"] == warranty_id
    assert reindexed.json()["chunks_created"] == uploaded["warranty_policy.pdf"]["chunk_count"]

    status = client.get(f"{BASE}/status", params={"owner_id": OWNER_A})
    assert status.status_code == 200
    assert status.json()["document_count"] == len(SAMPLE_FILES)
    assert status.json()["embedding_backend"] == "hashing"

    deleted = client.delete(f"{BASE}/documents/{warranty_id}", params={"owner_id": OWNER_A})
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert deleted.json()["chunks_deleted"] == uploaded["warranty_policy.pdf"]["chunk_count"]
    missing = client.get(f"{BASE}/documents/{warranty_id}", params={"owner_id": OWNER_A})
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "document_not_found"
    after_delete = client.post(
        f"{BASE}/retrieve",
        json={
            "owner_id": OWNER_A,
            "query": "What is the warranty period for the Industrial Sensor Kit?",
            "document_ids": [warranty_id],
        },
    ).json()
    assert after_delete["found"] is False


def test_api_owner_isolation(client: TestClient) -> None:
    alice = _upload(
        client, OWNER_A, "warranty_policy.pdf", (SAMPLES_DIR / "warranty_policy.pdf").read_bytes()
    )
    assert alice.status_code == 201
    document_id = alice.json()["document"]["document_id"]

    assert client.get(f"{BASE}/documents", params={"owner_id": OWNER_B}).json()["count"] == 0
    assert (
        client.get(f"{BASE}/documents/{document_id}", params={"owner_id": OWNER_B}).status_code
        == 404
    )
    assert (
        client.delete(f"{BASE}/documents/{document_id}", params={"owner_id": OWNER_B}).status_code
        == 404
    )
    assert (
        client.post(
            f"{BASE}/documents/{document_id}/reindex", params={"owner_id": OWNER_B}
        ).status_code
        == 404
    )
    bob_retrieval = client.post(
        f"{BASE}/retrieve",
        json={"owner_id": OWNER_B, "query": "Industrial Sensor Kit warranty"},
    ).json()
    assert bob_retrieval["found"] is False
    assert bob_retrieval["hits"] == []
    bob_answer = client.post(
        f"{BASE}/ask",
        json={"owner_id": OWNER_B, "query": "Industrial Sensor Kit warranty"},
    ).json()
    assert bob_answer["found"] is False
    assert bob_answer["retrieved_facts"] == []
    assert bob_answer["citations"] == []


def test_api_unsupported_corrupted_empty_and_oversize_files(client: TestClient) -> None:
    unsupported = _upload(client, OWNER_A, "malware.exe", b"MZ executable bytes")
    assert unsupported.status_code == 415
    assert unsupported.json()["error"]["code"] == "unsupported_document_format"

    corrupted = _upload(client, OWNER_A, "broken.pdf", b"%PDF-1.4 not actually valid")
    assert corrupted.status_code == 422
    assert corrupted.json()["error"]["code"] == "document_corrupted"

    empty = _upload(client, OWNER_A, "empty.txt", b"")
    assert empty.status_code == 422
    assert empty.json()["error"]["code"] == "document_empty"

    binary = _upload(client, OWNER_A, "binary.txt", b"abc\x00\x01\x02def")
    assert binary.status_code == 422
    assert binary.json()["error"]["code"] == "document_corrupted"

    assert client.get(f"{BASE}/documents", params={"owner_id": OWNER_A}).json()["count"] == 0


def test_api_oversize_upload_is_rejected(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, knowledge_max_upload_bytes=1024)
    app = create_app(settings)
    with TestClient(app) as limited_client:
        response = _upload(limited_client, OWNER_A, "large.txt", b"a" * 2048)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "document_too_large"


def test_api_sanitizes_uploaded_filename_and_validates_requests(client: TestClient) -> None:
    response = _upload(client, OWNER_A, "../../outside.txt", b"Lighthouse keepers log the tide.")
    assert response.status_code == 201, response.text
    assert response.json()["document"]["filename"] == "outside.txt"

    no_owner = client.post(
        f"{BASE}/documents", files={"file": ("note.txt", b"hello", "text/plain")}
    )
    assert no_owner.status_code == 422

    blank_query = client.post(f"{BASE}/retrieve", json={"owner_id": OWNER_A, "query": "   "})
    assert blank_query.status_code == 422

    bad_owner = client.post(f"{BASE}/retrieve", json={"owner_id": "   ", "query": "hello"})
    assert bad_owner.status_code == 422

    missing_doc = client.get(f"{BASE}/documents/does-not-exist", params={"owner_id": OWNER_A})
    assert missing_doc.status_code == 404


def test_api_ask_uses_loaded_engine_and_reports_invalid_citations(client: TestClient) -> None:
    uploaded = _upload(
        client, OWNER_A, "warranty_policy.pdf", (SAMPLES_DIR / "warranty_policy.pdf").read_bytes()
    )
    assert uploaded.status_code == 201

    class FakeEngine:
        def __init__(self) -> None:
            self.calls: list[tuple[str, object, str | None]] = []

        def generate(self, prompt: str, options: object, *, system_prompt: str | None = None):
            self.calls.append((prompt, options, system_prompt))
            return SimpleNamespace(
                text="The Industrial Sensor Kit has a 36-month warranty [S1]. Fake [S7].",
                model_id="fake-local-engine",
                stats={"completion_tokens": 13},
            )

    fake = FakeEngine()
    client.app.state.engine = fake
    response = client.post(
        f"{BASE}/ask",
        json={
            "owner_id": OWNER_A,
            "query": "What is the warranty period for the Industrial Sensor Kit?",
            "limit": 2,
            "max_tokens": 64,
            "temperature": 0.1,
        },
    )
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["found"] is True
    assert answer["answer_kind"] == "retrieved_facts_and_model_conclusion"
    assert answer["model_generated"] is True
    assert "[S1]" in answer["model_answer"]
    assert "[S7]" not in answer["model_answer"]
    assert answer["invalid_citations"] == ["S7"]
    assert answer["cited_source_ids"] == ["S1"]
    assert answer["generation_model_id"] == "fake-local-engine"
    assert answer["generation_stats"] == {"completion_tokens": 13}
    assert answer["retrieved_facts"][0]["passage"] == answer["citations"][0]["passage"]
    assert all(citation["filename"] == "warranty_policy.pdf" for citation in answer["citations"])

    assert len(fake.calls) == 1
    prompt, options, system_prompt = fake.calls[0]
    assert "36-month warranty" in prompt
    assert "Use ONLY the facts" in (system_prompt or "")
    assert options.max_tokens == 64
    assert options.temperature == 0.1


def test_api_ask_with_unloaded_engine_returns_facts_without_conclusion(client: TestClient) -> None:
    uploaded = _upload(
        client, OWNER_A, "backup_policy.txt", (SAMPLES_DIR / "backup_policy.txt").read_bytes()
    )
    assert uploaded.status_code == 201
    response = client.post(
        f"{BASE}/ask",
        json={"owner_id": OWNER_A, "query": "How often are backups taken?"},
    )
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["found"] is True
    assert answer["model_generated"] is False
    assert answer["model_answer"] is None
    assert answer["conclusion_status"] == "unavailable"
    assert answer["generation_error"]
    assert answer["retrieved_facts"]
    assert "every six hours" in answer["retrieved_facts"][0]["passage"]


def test_api_documents_persist_across_app_restart(settings: object) -> None:
    first_app = create_app(settings)  # type: ignore[arg-type]
    with TestClient(first_app) as first_client:
        uploaded = _upload(
            first_client,
            OWNER_A,
            "warranty_policy.pdf",
            (SAMPLES_DIR / "warranty_policy.pdf").read_bytes(),
        )
        assert uploaded.status_code == 201
        document_id = uploaded.json()["document"]["document_id"]

    second_app = create_app(settings)  # type: ignore[arg-type]
    with TestClient(second_app) as second_client:
        listed = second_client.get(f"{BASE}/documents", params={"owner_id": OWNER_A})
        assert listed.status_code == 200
        assert [doc["document_id"] for doc in listed.json()["documents"]] == [document_id]
        retrieved = second_client.post(
            f"{BASE}/retrieve",
            json={
                "owner_id": OWNER_A,
                "query": "What is the warranty period for the Industrial Sensor Kit?",
            },
        )
        assert retrieved.status_code == 200
        assert retrieved.json()["found"] is True
        assert retrieved.json()["hits"][0]["filename"] == "warranty_policy.pdf"
