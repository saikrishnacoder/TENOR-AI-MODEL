"""API tests for the memory routes: CRUD, retrieval, settings and owner isolation."""

from __future__ import annotations

from fastapi.testclient import TestClient

OWNER_A = "owner-alice"
OWNER_B = "owner-bob"


def create_memory(client: TestClient, owner: str = OWNER_A, **fields) -> dict:
    response = client.post("/api/v1/memory/memories", json={"owner_id": owner, **fields})
    assert response.status_code == 201, response.text
    return response.json()


class TestMemoryCrudRoutes:
    def test_create_get_list_patch_delete(self, client: TestClient):
        created = create_memory(
            client,
            content="Alice prefers Rust for CLI tools",
            category="preference",
            importance=0.8,
            tags=["rust"],
            metadata={"origin": "explicit"},
        )
        memory_id = created["id"]
        assert created["owner_id"] == OWNER_A
        assert created["category"] == "preference"

        fetched = client.get(f"/api/v1/memory/memories/{memory_id}", params={"owner_id": OWNER_A})
        assert fetched.status_code == 200
        assert fetched.json()["content"] == "Alice prefers Rust for CLI tools"

        listed = client.get(
            "/api/v1/memory/memories",
            params={"owner_id": OWNER_A, "category": "preference", "tag": "rust"},
        )
        assert listed.status_code == 200
        assert listed.json()["count"] == 1
        assert listed.json()["memories"][0]["id"] == memory_id

        patched = client.patch(
            f"/api/v1/memory/memories/{memory_id}",
            params={"owner_id": OWNER_A},
            json={"content": "Alice prefers Go for CLI tools", "importance": 0.9},
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["content"] == "Alice prefers Go for CLI tools"
        assert patched.json()["importance"] == 0.9

        deleted = client.delete(
            f"/api/v1/memory/memories/{memory_id}", params={"owner_id": OWNER_A}
        )
        assert deleted.status_code == 204
        missing = client.get(f"/api/v1/memory/memories/{memory_id}", params={"owner_id": OWNER_A})
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "memory_not_found"

    def test_short_term_without_session_is_422(self, client: TestClient):
        response = client.post(
            "/api/v1/memory/memories",
            json={"owner_id": OWNER_A, "content": "orphan", "category": "short_term"},
        )
        assert response.status_code == 422

    def test_empty_owner_is_422(self, client: TestClient):
        response = client.get("/api/v1/memory/memories", params={"owner_id": "  "})
        assert response.status_code == 422
        response = client.post("/api/v1/memory/memories", json={"owner_id": "", "content": "x"})
        assert response.status_code == 422

    def test_forget_many_and_expire_endpoints(self, client: TestClient):
        create_memory(client, content="short one", category="short_term", session_id="s1")
        create_memory(client, content="short two", category="short_term", session_id="s2")
        keep = create_memory(client, content="long keep", category="long_term")

        forgotten = client.post(
            "/api/v1/memory/memories/forget",
            json={"owner_id": OWNER_A, "session_id": "s1"},
        )
        assert forgotten.status_code == 200
        assert forgotten.json() == {"deleted": 1}

        expired = client.post("/api/v1/memory/memories/expire", json={"owner_id": OWNER_A})
        assert expired.status_code == 200
        assert expired.json() == {"purged": 0}

        listed = client.get("/api/v1/memory/memories", params={"owner_id": OWNER_A})
        remaining = {row["id"] for row in listed.json()["memories"]}
        assert keep["id"] in remaining
        assert len(remaining) == 2


class TestMemoryRetrievalRoutes:
    def test_retrieve_ranked_hits_with_explanation(self, client: TestClient):
        apollo = create_memory(
            client, content="Project Apollo launch deadline is March fifteenth", category="project"
        )
        create_memory(
            client, content="Project Borealis budget is forty thousand", category="project"
        )

        response = client.post(
            "/api/v1/memory/memories/retrieve",
            json={"owner_id": OWNER_A, "query": "Apollo launch deadline"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["found"] is True
        assert body["hits"][0]["memory"]["id"] == apollo["id"]
        assert body["hits"][0]["score"] > 0
        assert "apollo" in body["hits"][0]["matched_terms"]
        assert body["hits"][0]["explanation"]
        assert apollo["content"] in body["context_text"]

    def test_unmatched_query_returns_not_found_and_no_context(self, client: TestClient):
        create_memory(client, content="Alice likes green tea")
        response = client.post(
            "/api/v1/memory/memories/retrieve",
            json={"owner_id": OWNER_A, "query": "favorite football team"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["found"] is False
        assert body["hits"] == []
        assert body["context_text"] == ""
        assert body["note"]

    def test_session_isolation_over_http(self, client: TestClient):
        short = create_memory(
            client, content="session zebra secret", category="short_term", session_id="s1"
        )
        shared = create_memory(client, content="global zebra fact", category="long_term")

        s1 = client.post(
            "/api/v1/memory/memories/retrieve",
            json={"owner_id": OWNER_A, "query": "zebra", "session_id": "s1"},
        ).json()
        assert {hit["memory"]["id"] for hit in s1["hits"]} == {short["id"], shared["id"]}

        s2 = client.post(
            "/api/v1/memory/memories/retrieve",
            json={"owner_id": OWNER_A, "query": "zebra", "session_id": "s2"},
        ).json()
        assert {hit["memory"]["id"] for hit in s2["hits"]} == {shared["id"]}

    def test_owner_isolation_over_http(self, client: TestClient):
        secret = create_memory(client, OWNER_A, content="Alice pineapple vault code 4411")

        listed = client.get("/api/v1/memory/memories", params={"owner_id": OWNER_B})
        assert listed.status_code == 200
        assert listed.json()["count"] == 0

        fetched = client.get(
            f"/api/v1/memory/memories/{secret['id']}", params={"owner_id": OWNER_B}
        )
        assert fetched.status_code == 404
        patched = client.patch(
            f"/api/v1/memory/memories/{secret['id']}",
            params={"owner_id": OWNER_B},
            json={"content": "hijack"},
        )
        assert patched.status_code == 404
        deleted = client.delete(
            f"/api/v1/memory/memories/{secret['id']}", params={"owner_id": OWNER_B}
        )
        assert deleted.status_code == 404

        retrieved = client.post(
            "/api/v1/memory/memories/retrieve",
            json={"owner_id": OWNER_B, "query": "pineapple vault code"},
        ).json()
        assert retrieved["found"] is False
        still_there = client.get(
            f"/api/v1/memory/memories/{secret['id']}", params={"owner_id": OWNER_A}
        )
        assert still_there.status_code == 200
        assert still_there.json()["content"] == "Alice pineapple vault code 4411"


class TestMemorySettingsAndSummaryRoutes:
    def test_settings_round_trip_and_disable(self, client: TestClient):
        defaults = client.get("/api/v1/memory/settings", params={"owner_id": OWNER_A})
        assert defaults.status_code == 200
        assert defaults.json()["enabled"] is True

        created = create_memory(client, content="existing otter memory")
        updated = client.put(
            "/api/v1/memory/settings",
            json={
                "owner_id": OWNER_A,
                "enabled": False,
                "disabled_categories": ["knowledge"],
                "max_memories": 25,
            },
        )
        assert updated.status_code == 200, updated.text
        assert updated.json()["enabled"] is False
        assert updated.json()["max_memories"] == 25

        blocked = client.post(
            "/api/v1/memory/memories",
            json={"owner_id": OWNER_A, "content": "blocked attempt"},
        )
        assert blocked.status_code == 409
        assert blocked.json()["error"]["code"] == "memory_disabled"

        retrieved = client.post(
            "/api/v1/memory/memories/retrieve",
            json={"owner_id": OWNER_A, "query": "otter"},
        ).json()
        assert retrieved["enabled"] is False
        assert retrieved["found"] is False
        assert retrieved["hits"] == []

        # Data was retained while disabled.
        fetched = client.get(
            f"/api/v1/memory/memories/{created['id']}", params={"owner_id": OWNER_A}
        )
        assert fetched.status_code == 200

    def test_session_summary_endpoint(self, client: TestClient):
        first = create_memory(
            client,
            content="We chose SQLite for memory persistence.",
            category="short_term",
            session_id="s1",
        )
        create_memory(
            client,
            content="Other session content about zebras.",
            category="short_term",
            session_id="s2",
        )
        response = client.post(
            "/api/v1/memory/sessions/s1/summary",
            json={"owner_id": OWNER_A, "max_chars": 400, "forget_sources": True},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["sources_count"] == 1
        assert body["forgotten_sources"] == 1
        assert body["summary"]["category"] == "summary"
        assert body["summary"]["session_id"] == "s1"
        assert first["content"] in body["summary_text"]
        assert "zebras" not in body["summary_text"]

        gone = client.get(f"/api/v1/memory/memories/{first['id']}", params={"owner_id": OWNER_A})
        assert gone.status_code == 404

    def test_stats_endpoint(self, client: TestClient):
        create_memory(client, content="one", category="preference")
        create_memory(client, content="two", category="short_term", session_id="s1")
        stats = client.get("/api/v1/memory/stats", params={"owner_id": OWNER_A})
        assert stats.status_code == 200
        body = stats.json()
        assert body["total"] == 2
        assert body["active"] == 2
        assert body["by_category"]["preference"] == 1
        assert body["by_category"]["short_term"] == 1
