"""API tests for the conversation routes: owner scoping and error shapes."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mie.api.app import create_app
from mie.config.settings import Settings
from mie.core.exceptions import ConversationGenerationError

OWNER_A = "owner-alice"
OWNER_B = "owner-bob"


@pytest.fixture
def client(settings: Settings) -> TestClient:
    app = create_app(settings)
    return TestClient(app, raise_server_exceptions=False)


def make_session(client: TestClient, owner: str = OWNER_A, **fields) -> str:
    response = client.post("/api/v1/conversations/sessions", json={"owner_id": owner, **fields})
    assert response.status_code == 201, response.text
    return response.json()["session_id"]


class TestSessionRoutes:
    def test_create_list_get(self, client):
        session_id = make_session(client, title="Support", system_instructions="Be terse.")
        got = client.get(
            f"/api/v1/conversations/sessions/{session_id}", params={"owner_id": OWNER_A}
        )
        assert got.status_code == 200
        assert got.json()["title"] == "Support"
        listed = client.get("/api/v1/conversations/sessions", params={"owner_id": OWNER_A}).json()
        assert listed["count"] == 1 and listed["sessions"][0]["session_id"] == session_id

    def test_owner_isolation_on_every_verb(self, client):
        session_id = make_session(client)
        headers_b = {"owner_id": OWNER_B}
        assert (
            client.get(f"/api/v1/conversations/sessions/{session_id}", params=headers_b).status_code
            == 404
        )
        assert (
            client.patch(
                f"/api/v1/conversations/sessions/{session_id}",
                params=headers_b,
                json={"title": "stolen"},
            ).status_code
            == 404
        )
        assert (
            client.delete(
                f"/api/v1/conversations/sessions/{session_id}", params=headers_b
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/v1/conversations/sessions/{session_id}/reset", json=headers_b
            ).status_code
            == 404
        )
        # The real owner still sees it, unchanged.
        assert (
            client.get(
                f"/api/v1/conversations/sessions/{session_id}", params={"owner_id": OWNER_A}
            ).json()["title"]
            is None
        )

    def test_messages_scoped_to_owner(self, client):
        session_id = make_session(client)
        added = client.post(
            f"/api/v1/conversations/sessions/{session_id}/messages",
            json={"owner_id": OWNER_A, "content": "private note"},
        )
        assert added.status_code == 200
        foreign = client.post(
            f"/api/v1/conversations/sessions/{session_id}/messages",
            json={"owner_id": OWNER_B, "content": "sneak"},
        )
        assert foreign.status_code == 404
        listed = client.get(
            f"/api/v1/conversations/sessions/{session_id}/messages",
            params={"owner_id": OWNER_A},
        ).json()
        assert [m["content"] for m in listed["messages"]] == ["private note"]

    def test_reset_endpoint(self, client):
        session_id = make_session(client, system_instructions="Stay terse.")
        client.post(
            f"/api/v1/conversations/sessions/{session_id}/messages",
            json={"owner_id": OWNER_A, "content": "to be wiped"},
        )
        reset = client.post(
            f"/api/v1/conversations/sessions/{session_id}/reset",
            json={"owner_id": OWNER_A},
        )
        assert reset.status_code == 200
        assert reset.json()["message_count"] == 0
        assert reset.json()["system_instructions"] == "Stay terse."


class TestContextAndChatRoutes:
    def test_context_reports_usage(self, client):
        session_id = make_session(client, system_instructions="Use markdown.")
        client.post(
            f"/api/v1/conversations/sessions/{session_id}/messages",
            json={"owner_id": OWNER_A, "content": "hello"},
        )
        response = client.post(
            f"/api/v1/conversations/sessions/{session_id}/context",
            json={"owner_id": OWNER_A, "prompt": "who am I talking to?"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["usage"]["total_tokens"] > 0
        assert "Use markdown." in body["prompt"]
        assert body["prompt"].strip().endswith("### Assistant:")

    def test_context_refreshes_the_loaded_model_tokenizer(self, client, monkeypatch):
        session_id = make_session(client)
        refreshed = []
        monkeypatch.setattr(
            client.app.state.conversations,
            "refresh_token_counter",
            lambda: refreshed.append(True),
        )

        response = client.post(
            f"/api/v1/conversations/sessions/{session_id}/context",
            json={"owner_id": OWNER_A, "prompt": "use the actual tokenizer"},
        )

        assert response.status_code == 200
        assert refreshed == [True]

    def test_chat_without_backend_is_409(self, client):
        session_id = make_session(client)
        response = client.post(
            f"/api/v1/conversations/sessions/{session_id}/chat",
            json={"owner_id": OWNER_A, "content": "hello"},
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == ConversationGenerationError.code

    def test_chat_round_trip_with_bound_generator(self, client):
        def fake(prompt: str):
            return type("R", (), {"text": f"ack:{prompt[-8:]}", "stats": None})()

        session_id = make_session(client)
        client.app.state.conversations.bind(fake)
        response = client.post(
            f"/api/v1/conversations/sessions/{session_id}/chat",
            json={"owner_id": OWNER_A, "content": "ping"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["reply"]["role"] == "assistant"
        history = client.get(
            f"/api/v1/conversations/sessions/{session_id}/messages",
            params={"owner_id": OWNER_A},
        ).json()
        assert [m["role"] for m in history["messages"]] == ["user", "assistant"]

    def test_stream_emits_deltas_and_final(self, client):
        def fake_stream(prompt: str):
            yield from ("hel", "lo ", "there")

        session_id = make_session(client)
        client.app.state.conversations.bind(None, fake_stream)
        with client.stream(
            "POST",
            f"/api/v1/conversations/sessions/{session_id}/stream",
            json={"owner_id": OWNER_A, "content": "say it"},
        ) as response:
            assert response.status_code == 200
            body = "".join(response.iter_text())
        assert "hel" in body and "there" in body
        assert '"done": true' in body

    def test_validation_rejects_bad_owner_and_strategy(self, client):
        assert (
            client.post("/api/v1/conversations/sessions", json={"owner_id": ""}).status_code == 422
        )
        assert (
            client.post(
                "/api/v1/conversations/sessions",
                json={"owner_id": OWNER_A, "strategy": "nonsense"},
            ).status_code
            == 422
        )

    def test_overflow_strategy_error_surface(self, client):
        session_id = make_session(
            client,
            max_context_tokens=200,
            reserved_output_tokens=40,
            strategy="error",
        )
        for i in range(5):
            client.post(
                f"/api/v1/conversations/sessions/{session_id}/messages",
                json={"owner_id": OWNER_A, "content": f"filler {i} " + "long " * 30},
            )
            client.post(
                f"/api/v1/conversations/sessions/{session_id}/messages",
                json={"owner_id": OWNER_A, "content": "ok"},
            )
        response = client.post(
            f"/api/v1/conversations/sessions/{session_id}/context",
            json={"owner_id": OWNER_A, "prompt": "more"},
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "context_overflow"
