"""Local API security: Host allowlist and optional bearer token."""

from __future__ import annotations

import contextlib
import hmac
import os
import secrets
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import HTTPException, Request, status
from starlette.responses import Response

from mie.config.settings import Settings
from mie.core.exceptions import AuthenticationError

TOKEN_HEADER = "Authorization"
TOKEN_SCHEME = "Bearer"

CSP_API = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
CSP_STUDIO = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "font-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; "
    "base-uri 'none'; form-action 'self'"
)
CSP_DOCS = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://cdn.jsdelivr.net https://fastapi.tiangolo.com; "
    "font-src 'self' https://cdn.jsdelivr.net data:; frame-ancestors 'none'; base-uri 'none'"
)


def read_or_create_token(token_path: Path) -> str | None:
    """Return the local API token, creating a random one when absent.

    The file is created atomically with owner-only permissions so the token is
    never world-readable, even briefly. Returns ``None`` when the file exists
    but cannot be read; the caller then fails closed (requests without a token
    are rejected).
    """
    token_path = Path(token_path)
    try:
        if token_path.is_file():
            token = token_path.read_text(encoding="utf-8").strip()
            return token or None
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token = secrets.token_urlsafe(32)
        try:
            fd = os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            existing = token_path.read_text(encoding="utf-8").strip()
            return existing or None
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(token)
        except OSError:
            with contextlib.suppress(OSError):
                token_path.unlink()
            raise
        if os.name != "nt":
            os.chmod(token_path, 0o600)
        return token
    except OSError:
        return None


def extract_bearer(request: Request) -> str | None:
    header = request.headers.get(TOKEN_HEADER, "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() != TOKEN_SCHEME.lower() or not value.strip():
        return None
    return value.strip()


def verify_token(request: Request, expected: str) -> None:
    provided = extract_bearer(request)
    if provided is None:
        raise AuthenticationError("Missing bearer token")
    if not hmac.compare_digest(provided.encode(), expected.encode()):
        raise AuthenticationError("Invalid bearer token")


async def enforce_host_header(request: Request, settings: Settings) -> None:
    """Reject requests whose Host header is not a configured local host.

    Blocks DNS-rebinding attacks against a loopback-only API.
    """
    host = request.headers.get("host", "").split(":", 1)[0].strip().lower()
    if host not in settings.allowed_hosts:
        raise HTTPException(
            status_code=status.HTTP_421_MISDIRECTED_REQUEST,
            detail=f"Host header not allowed: {host or '(missing)'}",
        )


def _normalise_origin(value: str) -> str | None:
    try:
        parsed = urlsplit(value.strip())
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        return None
    return f"{parsed.scheme}://{parsed.netloc}".lower()


def origin_is_allowed(origin: str, host_header: str, settings: Settings) -> bool:
    """Allow same-origin browser requests and explicitly configured CORS origins.

    A malicious page on another site can still make the browser *send* a simple
    cross-origin request to a loopback server; rejecting its Origin stops the
    side effect (drive-by CSRF against the local API).
    """
    normalised = _normalise_origin(origin)
    if normalised is None:
        return False
    if normalised in {item.lower() for item in settings.cors_origins}:
        return True
    parsed = urlsplit(normalised)
    try:
        request = urlsplit(f"//{host_header}")
        request_host = (request.hostname or "").lower()
        request_port = request.port
    except ValueError:
        return False
    origin_host = (parsed.hostname or "").lower()
    if not origin_host or origin_host != request_host or origin_host not in settings.allowed_hosts:
        return False
    if request_port is not None:
        origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if origin_port != request_port:
            return False
    return True


def apply_security_headers(response: Response, path: str) -> None:
    """Attach browser hardening headers to every response."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
    if path.startswith(("/api/", "/v1/")):
        response.headers.setdefault("Content-Security-Policy", CSP_API)
        response.headers.setdefault("Cache-Control", "no-store")
    elif path in {"/docs", "/redoc"} or path.startswith(("/docs/", "/redoc/")):
        response.headers.setdefault("Content-Security-Policy", CSP_DOCS)
    else:
        response.headers.setdefault("Content-Security-Policy", CSP_STUDIO)
        if path == "/" or path.endswith(".html"):
            response.headers.setdefault("Cache-Control", "no-store")


async def enforce_body_limit(request: Request, settings: Settings) -> None:
    """Reject oversized bodies before they are parsed."""
    length_header = request.headers.get("content-length")
    if length_header is not None:
        try:
            if int(length_header) > settings.max_request_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Request body exceeds {settings.max_request_bytes} bytes",
                )
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid Content-Length header",
            ) from None
