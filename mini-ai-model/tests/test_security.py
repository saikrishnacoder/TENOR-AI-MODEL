"""Security middleware: Host allowlist, body limit and bearer tokens."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_settings


class TestHostAllowlist:
    def test_allowed_host_passes(self, client: TestClient) -> None:
        response = client.get("/api/v1/system/health", headers={"Host": "testserver"})
        assert response.status_code == 200

    def test_foreign_host_is_rejected(self, client: TestClient) -> None:
        response = client.get("/api/v1/system/health", headers={"Host": "evil.example.com"})
        assert response.status_code == 421
        assert response.json()["error"]["code"] == "invalid_host"

    def test_port_suffix_is_ignored(self, client: TestClient) -> None:
        response = client.get("/api/v1/system/health", headers={"Host": "testserver:9999"})
        assert response.status_code == 200


class TestBodyLimit:
    def test_oversized_body_rejected(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/system/health",
            content=b"x" * 64,
            headers={"Content-Length": str(client.app.state.settings.max_request_bytes + 1)},
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"

    def test_invalid_content_length_rejected(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/system/health", content=b"x", headers={"Content-Length": "not-a-number"}
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_content_length"


class TestTokenAuthentication:
    @pytest.fixture()
    def token_client(self, tmp_path: Path) -> TestClient:
        settings = make_settings(tmp_path, require_token=True)
        app = create_app_instance(settings)
        with TestClient(
            app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)
        ) as test_client:
            yield test_client

    def test_request_without_token_rejected(self, token_client: TestClient) -> None:
        response = token_client.get("/api/v1/system/health")
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "authentication_required"

    def test_request_with_wrong_token_rejected(self, token_client: TestClient) -> None:
        response = token_client.get(
            "/api/v1/system/health", headers={"Authorization": "Bearer wrong-token"}
        )
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "authentication_required"

    def test_request_with_correct_token_passes(self, token_client: TestClient) -> None:
        token = token_client.app.state.token
        assert token
        response = token_client.get(
            "/api/v1/system/health", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200

    def test_token_is_injected_into_studio_page(self, token_client: TestClient) -> None:
        token = token_client.app.state.token
        html = token_client.get("/").text
        assert f'content="{token}"' in html

    def test_remote_studio_requires_manual_token(self, tmp_path: Path) -> None:
        settings = make_settings(
            tmp_path, require_token=True, allow_non_local_bind=True, host="0.0.0.0"
        )
        with TestClient(create_app_instance(settings)) as client:
            response = client.get("/")
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert client.app.state.token
            assert client.app.state.token not in response.text
            assert client.get("/api/v1/system/health").status_code == 401

    def test_no_token_header_without_auth(self, client: TestClient) -> None:
        assert client.get("/api/v1/system/health").status_code == 200
        assert client.app.state.token is None

    def test_token_file_created_with_restrictive_content(self, tmp_path: Path) -> None:
        from mie.api.security import read_or_create_token

        token_path = tmp_path / "data" / "secret.key"
        first = read_or_create_token(token_path)
        assert first
        assert read_or_create_token(token_path) == first, "token must be stable across restarts"

    def test_unreadable_token_fails_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mie.api.security import read_or_create_token

        token_path = tmp_path / "secret.key"
        token_path.write_text("token", encoding="utf-8")

        def broken_read(self: Path, *args: object, **kwargs: object) -> str:
            raise OSError("denied")

        monkeypatch.setattr(Path, "read_text", broken_read)
        assert read_or_create_token(token_path) is None


class TestOriginProtection:
    def test_cross_origin_request_is_rejected(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/system/health",
            content=b"{}",
            headers={"Origin": "https://evil.example"},
        )
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "invalid_origin"

    def test_null_origin_is_rejected(self, client: TestClient) -> None:
        response = client.get("/api/v1/system/health", headers={"Origin": "null"})
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "invalid_origin"

    def test_same_origin_request_is_allowed(self, client: TestClient) -> None:
        response = client.get("/api/v1/system/health", headers={"Origin": "http://testserver"})
        assert response.status_code == 200

    def test_same_host_different_port_origin_is_rejected(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/system/health",
            content=b"{}",
            headers={"Host": "testserver:8000", "Origin": "http://testserver:9000"},
        )
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "invalid_origin"

    def test_configured_cors_origin_is_allowed(self, tmp_path: Path) -> None:
        settings = make_settings(tmp_path, cors_origins=["http://localhost:5173"])
        app = create_app_instance(settings)
        with TestClient(app) as cors_client:
            preflight = cors_client.options(
                "/api/v1/system/health",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers["access-control-allow-origin"] == "http://localhost:5173"
            response = cors_client.get(
                "/api/v1/system/health", headers={"Origin": "http://localhost:5173"}
            )
            assert response.status_code == 200

    def test_sec_fetch_site_cross_site_without_origin_is_rejected(self, client: TestClient) -> None:
        response = client.post(
            "/api/v1/system/health",
            content=b"{}",
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "invalid_origin"


class TestSecurityHeaders:
    def test_api_responses_carry_hardening_headers(self, client: TestClient) -> None:
        response = client.get("/api/v1/system/health")
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"
        assert "default-src 'none'" in response.headers["content-security-policy"]
        assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
        assert response.headers["cache-control"] == "no-store"

    def test_studio_page_is_not_cacheable_and_not_frameable(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200
        assert response.headers["x-content-type-options"] == "nosniff"
        assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
        assert response.headers["cache-control"] == "no-store"

    def test_rejected_host_still_carries_headers(self, client: TestClient) -> None:
        response = client.get("/api/v1/system/health", headers={"Host": "evil.example.com"})
        assert response.status_code == 421
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"


class TestBindAndCorsConfiguration:
    def test_non_loopback_bind_is_rejected_by_default(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="loopback"):
            make_settings(tmp_path, host="0.0.0.0")

    def test_non_loopback_bind_requires_token(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="require_token"):
            make_settings(tmp_path, host="0.0.0.0", allow_non_local_bind=True)
        settings = make_settings(
            tmp_path,
            host="0.0.0.0",
            allow_non_local_bind=True,
            require_token=True,
        )
        assert settings.host == "0.0.0.0"

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
    def test_loopback_bind_is_accepted(self, tmp_path: Path, host: str) -> None:
        assert make_settings(tmp_path, host=host).host == host

    def test_cors_wildcard_and_null_are_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="wildcards"):
            make_settings(tmp_path, cors_origins=["*"])
        with pytest.raises(ValueError, match="wildcards"):
            make_settings(tmp_path, cors_origins=["null"])
        with pytest.raises(ValueError, match="valid origin"):
            make_settings(tmp_path, cors_origins=["http://localhost:5173/path"])

    def test_cors_origins_are_normalised(self, tmp_path: Path) -> None:
        settings = make_settings(tmp_path, cors_origins=["HTTP://LocalHost:5173/"])
        assert settings.cors_origins == ["http://localhost:5173"]

    def test_allowed_hosts_wildcard_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="wildcards"):
            make_settings(tmp_path, allowed_hosts=["*"])

    def test_cli_refuses_non_loopback_bind(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from mie import cli
        from mie.config.settings import get_settings

        get_settings.cache_clear()
        try:
            monkeypatch.setattr(
                "uvicorn.run", lambda *a, **k: pytest.fail("uvicorn.run must not be reached")
            )
            assert cli.main(["serve", "--host", "0.0.0.0"]) == 2
            assert "refusing to bind" in capsys.readouterr().err
        finally:
            get_settings.cache_clear()


class TestSecretAndPreviewHygiene:
    @pytest.mark.skipif(os.name == "nt", reason="POSIX file mode bits only")
    def test_token_file_is_owner_only(self, tmp_path: Path) -> None:
        from mie.api.security import read_or_create_token

        token_path = tmp_path / "data" / "secret.key"
        assert read_or_create_token(token_path)
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600

    def test_audit_preview_redacts_sensitive_argument_values(self) -> None:
        from mie.tools.schemas import arguments_preview

        preview = arguments_preview(
            {
                "data": {"password": "hunter2", "note": "private payload"},
                "content": "confidential document body",
                "path": "notes.txt",
                "expression": "2+2",
            }
        )
        assert "hunter2" not in preview
        assert "private payload" not in preview
        assert "confidential document body" not in preview
        assert "notes.txt" in preview
        assert "2+2" in preview
        assert "<redacted:" in preview

    def test_downloader_rejects_non_http_urls(self, tmp_path: Path) -> None:
        from mie.core.exceptions import ModelDownloadError
        from mie.models.downloader import Downloader

        def opener(*args: object, **kwargs: object) -> object:
            pytest.fail("opener must not be called for a rejected URL")

        downloader = Downloader(opener=opener)
        for url in (
            "file:///C:/Windows/win.ini",
            "ftp://example.com/model.gguf",
            "data:text/plain,hello",
            "not-a-url",
        ):
            with pytest.raises(ModelDownloadError):
                downloader.download(url=url, target=tmp_path / "model.gguf")


def create_app_instance(settings):
    from mie.api.app import create_app

    return create_app(settings)
