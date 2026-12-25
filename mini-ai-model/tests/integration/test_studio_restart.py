"""Exercise two complete lifespans against the same temporary, durable Studio stores."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mie.api.app import create_app
from mie.config.settings import Settings
from mie.runtime.launcher import studio_lock
from mie.runtime.local_check import local_studio_settings


@pytest.mark.integration
def test_authenticated_chat_survives_restart(tmp_path: Path) -> None:
    if os.environ.get("MIE_RUN_INTEGRATION") != "1":
        pytest.skip("set MIE_RUN_INTEGRATION=1 to use installed weights")
    source = local_studio_settings()
    if not source.database_path.exists():
        pytest.skip("no installed registry")

    # Never copy the operator's token or chat history into a test profile.
    profile = Settings(
        _env_file=None,
        environment="production",
        data_dir=tmp_path,
        model_dir=source.model_directory,
        startup_model=source.startup_model,
        allowed_hosts=["testserver"],
        require_token=True,
    )
    with (
        closing(
            sqlite3.connect(source.database_path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as src,
        closing(sqlite3.connect(profile.database_path)) as dst,
    ):
        if not src.execute(
            "SELECT 1 FROM installations WHERE model_id=?", (source.startup_model,)
        ).fetchone():
            pytest.skip("the selected local Studio checkpoint is not installed")
        src.backup(dst)

    owner = {"owner_id": "restart-test"}
    root = "/api/v1/conversations/sessions"
    with studio_lock(tmp_path), TestClient(create_app(profile)) as client:
        assert client.get(root, params=owner).status_code == 401
        token = profile.token_path.read_text(encoding="utf-8").strip()
        client.headers["Authorization"] = f"Bearer {token}"
        assert client.get("/api/v1/runtime/status").json()["inference_ready"]
        session_id = client.post(root, json=owner).raise_for_status().json()["session_id"]
        session = f"{root}/{session_id}"
        prompt = "Remember our project name Blue Heron. Reply only OK."
        first = client.post(session + "/chat", json={**owner, "content": prompt})
        first.raise_for_status()
        assert first.json()["reply"]["content"].strip()

    with studio_lock(tmp_path), TestClient(create_app(profile)) as client:
        assert client.get(session, params=owner).status_code == 401
        client.headers["Authorization"] = f"Bearer {token}"
        assert client.get(session, params={"owner_id": "different"}).status_code == 404
        history = client.get(session + "/messages", params=owner).raise_for_status().json()
        assert history["count"] == 2 and history["messages"][0]["content"] == prompt
        followup = "What was our project called? Reply with its name only."
        reply = client.post(session + "/chat", json={**owner, "content": followup})
        assert "blue heron" in reply.raise_for_status().json()["reply"]["content"].lower()
        assert client.get(session + "/messages", params=owner).json()["count"] == 4
        assert client.delete(session, params=owner).status_code == 204
        assert client.get(root, params=owner).json()["count"] == 0
