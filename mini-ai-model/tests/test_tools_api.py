"""HTTP tests for the tool routes: registry, execution, approvals, permissions, audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

OWNER = "alice"
OTHER = "bob"


def _create_file(client: TestClient, name: str, content: str) -> None:
    root = client.app.state.settings.tool_files_directory
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(content, encoding="utf-8")


def test_list_and_describe_tools(client: TestClient) -> None:
    response = client.get("/api/v1/tools")
    assert response.status_code == 200, response.text
    tools = response.json()
    assert [tool["name"] for tool in tools] == [
        "calculator",
        "datetime",
        "document_reader",
        "file_metadata",
        "json_processor",
        "knowledge_search",
    ]
    reader = client.get("/api/v1/tools/document_reader")
    assert reader.status_code == 200
    body = reader.json()
    assert body["requires_approval"] is True
    assert body["parameters_schema"]["additionalProperties"] is False
    missing = client.get("/api/v1/tools/shell_exec")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "tool_not_found"


def test_execute_calculator_and_validation_errors(client: TestClient) -> None:
    ok = client.post(
        "/api/v1/tools/calculator/execute",
        json={"owner_id": OWNER, "arguments": {"expression": "6 * 7"}},
    )
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert body["output"]["result"] == 42.0
    assert body["untrusted"] is True
    assert body["audit_id"] > 0

    extra = client.post(
        "/api/v1/tools/calculator/execute",
        json={"owner_id": OWNER, "arguments": {"expression": "1+1", "extra": True}},
    )
    assert extra.status_code == 422
    error = extra.json()["error"]
    assert error["code"] == "tool_validation_error"
    assert error["details"]["audit_id"] > 0

    code_like = client.post(
        "/api/v1/tools/calculator/execute",
        json={"owner_id": OWNER, "arguments": {"expression": "__import__('os')"}},
    )
    assert code_like.status_code == 422

    unknown = client.post(
        "/api/v1/tools/shell_exec/execute",
        json={"owner_id": OWNER, "arguments": {"command": "whoami"}},
    )
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "tool_not_found"


def test_approval_flow_over_http(client: TestClient) -> None:
    _create_file(client, "notes.txt", "Hello over HTTP.")
    first = client.post(
        "/api/v1/tools/document_reader/execute",
        json={"owner_id": OWNER, "arguments": {"path": "notes.txt"}},
    )
    assert first.status_code == 428, first.text
    details = first.json()["error"]["details"]
    assert first.json()["error"]["code"] == "tool_approval_required"
    assert details["reason"] == "approval_required"
    approval_id = details["approval_id"]

    listing = client.get("/api/v1/tools/approvals", params={"owner_id": OWNER})
    assert listing.status_code == 200
    assert listing.json()["count"] == 1
    assert listing.json()["approvals"][0]["status"] == "pending"
    assert listing.json()["approvals"][0]["approval_id"] == approval_id

    decision = client.post(
        f"/api/v1/tools/approvals/{approval_id}/decision",
        json={"owner_id": OWNER, "approve": True},
    )
    assert decision.status_code == 200, decision.text
    assert decision.json()["status"] == "approved"

    executed = client.post(
        "/api/v1/tools/document_reader/execute",
        json={"owner_id": OWNER, "arguments": {"path": "notes.txt"}, "approval_id": approval_id},
    )
    assert executed.status_code == 200, executed.text
    result = executed.json()
    assert result["output"]["text"] == "Hello over HTTP."
    assert result["untrusted"] is True
    assert result["approval_id"] == approval_id

    replay = client.post(
        "/api/v1/tools/document_reader/execute",
        json={"owner_id": OWNER, "arguments": {"path": "notes.txt"}, "approval_id": approval_id},
    )
    assert replay.status_code == 428
    assert replay.json()["error"]["details"]["reason"] == "approval_already_used"

    # A decided approval cannot be flipped again.
    second_decision = client.post(
        f"/api/v1/tools/approvals/{approval_id}/decision",
        json={"owner_id": OWNER, "approve": False},
    )
    assert second_decision.status_code == 403


def test_approvals_are_owner_isolated_over_http(client: TestClient) -> None:
    _create_file(client, "notes.txt", "private notes")
    first = client.post(
        "/api/v1/tools/document_reader/execute",
        json={"owner_id": OWNER, "arguments": {"path": "notes.txt"}},
    )
    approval_id = first.json()["error"]["details"]["approval_id"]

    assert client.get("/api/v1/tools/approvals", params={"owner_id": OTHER}).json()["count"] == 0
    foreign_decision = client.post(
        f"/api/v1/tools/approvals/{approval_id}/decision",
        json={"owner_id": OTHER, "approve": True},
    )
    assert foreign_decision.status_code == 404
    foreign_exec = client.post(
        "/api/v1/tools/document_reader/execute",
        json={
            "owner_id": OTHER,
            "arguments": {"path": "notes.txt"},
            "approval_id": approval_id,
        },
    )
    assert foreign_exec.status_code == 428
    assert foreign_exec.json()["error"]["details"]["reason"] == "approval_not_found"
    unknown = client.post(
        "/api/v1/tools/approvals/does-not-exist/decision",
        json={"owner_id": OWNER, "approve": True},
    )
    assert unknown.status_code == 404


def test_permission_management_and_denial_over_http(client: TestClient) -> None:
    update = client.put(
        "/api/v1/tools/permissions",
        json={"owner_id": OWNER, "tool": "calculator", "allowed": False},
    )
    assert update.status_code == 200, update.text
    permissions = update.json()
    assert permissions["network_access"] is False
    assert permissions["shell_access"] is False
    calculator = next(tool for tool in permissions["tools"] if tool["tool"] == "calculator")
    assert calculator["allowed"] is False

    denied = client.post(
        "/api/v1/tools/calculator/execute",
        json={"owner_id": OWNER, "arguments": {"expression": "1+1"}},
    )
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "tool_permission_denied"

    # Credentials-free actions of another owner are unaffected.
    other = client.post(
        "/api/v1/tools/calculator/execute",
        json={"owner_id": OTHER, "arguments": {"expression": "1+1"}},
    )
    assert other.status_code == 200

    forbidden = client.put(
        "/api/v1/tools/permissions",
        json={"owner_id": OWNER, "tool": "shell_exec", "allowed": True},
    )
    assert forbidden.status_code == 404

    audit = client.get("/api/v1/tools/audit", params={"owner_id": OWNER}).json()
    assert audit["records"][0]["status"] == "denied"
    assert audit["records"][0]["error_code"] == "tool_permission_denied"
    record_id = audit["records"][0]["record_id"]
    assert (
        client.get(f"/api/v1/tools/audit/{record_id}", params={"owner_id": OWNER}).status_code
        == 200
    )
    assert (
        client.get(f"/api/v1/tools/audit/{record_id}", params={"owner_id": OTHER}).status_code
        == 404
    )
    assert (
        client.get("/api/v1/tools/audit", params={"owner_id": OTHER}).json()["records"][0]["tool"]
        == "calculator"
    )


def test_directory_management_over_http(client: TestClient, tmp_path: Path) -> None:
    extra = tmp_path / "approved_docs"
    extra.mkdir()
    (extra / "guide.txt").write_text("Guide content", encoding="utf-8")

    blocked = client.post(
        "/api/v1/tools/file_metadata/execute",
        json={"owner_id": OWNER, "arguments": {"path": "guide.txt"}},
    )
    assert blocked.status_code == 422

    first = client.post("/api/v1/tools/directories", json={"owner_id": OWNER, "path": str(extra)})
    assert first.status_code == 428, first.text
    approval_id = first.json()["error"]["details"]["approval_id"]
    decided = client.post(
        f"/api/v1/tools/approvals/{approval_id}/decision",
        json={"owner_id": OWNER, "approve": True},
    )
    assert decided.status_code == 200
    added = client.post(
        "/api/v1/tools/directories",
        json={"owner_id": OWNER, "path": str(extra), "approval_id": approval_id},
    )
    assert added.status_code == 201, added.text
    directory_id = added.json()["directory_id"]

    allowed = client.post(
        "/api/v1/tools/file_metadata/execute",
        json={"owner_id": OWNER, "arguments": {"path": "guide.txt"}},
    )
    assert allowed.status_code == 200, allowed.text
    assert allowed.json()["output"]["path"] == "guide.txt"

    root_attempt = client.post(
        "/api/v1/tools/directories",
        json={"owner_id": OWNER, "path": str(Path(tmp_path.anchor))},
    )
    assert root_attempt.status_code == 422

    listed = client.get("/api/v1/tools/directories", params={"owner_id": OWNER})
    assert listed.json()["count"] == 1
    removed = client.delete(f"/api/v1/tools/directories/{directory_id}", params={"owner_id": OWNER})
    assert removed.status_code == 200
    assert removed.json()["removed"] is True
    after = client.post(
        "/api/v1/tools/file_metadata/execute",
        json={"owner_id": OWNER, "arguments": {"path": "guide.txt"}},
    )
    assert after.status_code == 422


def test_knowledge_search_tool_http_isolation(client: TestClient) -> None:
    upload = client.post(
        "/api/v1/knowledge/documents",
        data={"owner_id": OWNER},
        files={
            "file": (
                "towel.txt",
                b"Always bring a towel to the restaurant at the end.",
                "text/plain",
            )
        },
    )
    assert upload.status_code == 201, upload.text

    alice = client.post(
        "/api/v1/tools/knowledge_search/execute",
        json={"owner_id": OWNER, "arguments": {"query": "towel restaurant", "limit": 3}},
    )
    assert alice.status_code == 200, alice.text
    assert alice.json()["output"]["found"] is True
    assert alice.json()["output"]["hits"][0]["filename"] == "towel.txt"
    assert alice.json()["untrusted"] is True

    bob = client.post(
        "/api/v1/tools/knowledge_search/execute",
        json={"owner_id": OTHER, "arguments": {"query": "towel restaurant", "limit": 3}},
    )
    assert bob.status_code == 200, bob.text
    assert bob.json()["output"]["found"] is False
    assert bob.json()["output"]["hits"] == []


def test_malformed_requests_are_rejected(client: TestClient) -> None:
    missing_owner: Any = client.post(
        "/api/v1/tools/calculator/execute", json={"arguments": {"expression": "1+1"}}
    )
    assert missing_owner.status_code == 422
    bad_owner = client.post(
        "/api/v1/tools/calculator/execute",
        json={"owner_id": "", "arguments": {"expression": "1+1"}},
    )
    assert bad_owner.status_code == 422
    assert bad_owner.json()["error"]["code"] == "tool_validation_error"
    not_object = client.post(
        "/api/v1/tools/calculator/execute",
        json={"owner_id": OWNER, "arguments": "1+1"},
    )
    assert not_object.status_code == 422
