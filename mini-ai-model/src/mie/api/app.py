"""FastAPI application factory: local API plus the Mini AI Studio shell."""

from __future__ import annotations

import asyncio
import hmac
import logging
import re
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from html import escape as html_escape
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from mie import __version__
from mie.api.errors import register_exception_handlers
from mie.api.routes import completions
from mie.api.routes import conversations as conversation_routes
from mie.api.routes import evaluation as evaluation_routes
from mie.api.routes import inference as inference_routes
from mie.api.routes import knowledge as knowledge_routes
from mie.api.routes import memory as memory_routes
from mie.api.routes import models as model_routes
from mie.api.routes import public as public_routes
from mie.api.routes import runtime as runtime_routes
from mie.api.routes import system as system_routes
from mie.api.routes import tasks as task_routes
from mie.api.routes import tools as tool_routes
from mie.api.routes import training as training_routes
from mie.api.security import (
    apply_security_headers,
    extract_bearer,
    origin_is_allowed,
    read_or_create_token,
)
from mie.config.settings import Settings, get_settings, is_loopback_host
from mie.context.conversation import ConversationManager, engine_generator, engine_streamer
from mie.context.session_manager import SessionManager
from mie.context.store import SQLiteSessionStore
from mie.core.logging import configure_logging
from mie.evaluation.manager import EvaluationManager
from mie.inference.engine import InferenceEngine
from mie.inference.llamacpp import build_backend
from mie.knowledge.manager import KnowledgeManager
from mie.memory.manager import MemoryManager
from mie.memory.store import SQLiteMemoryStore
from mie.models.catalog import catalogue_records, load_catalog
from mie.models.manager import ModelManager
from mie.models.registry import ModelRegistry
from mie.tasks.service import TaskService
from mie.tools.manager import ToolManager
from mie.training.manager import TrainingManager

logger = logging.getLogger("mie.api")

STUDIO_DIR = Path(__file__).resolve().parents[1] / "studio"
TOKEN_PLACEHOLDER = 'name="mie-token" content=""'

DESCRIPTION = """
Local REST API for the Mini Intelligence Engine.

The service binds to 127.0.0.1 by default and exposes health, hardware facts,
model management, local text generation (complete and SSE stream), persistent
owner-scoped memory, retrieval-augmented answers over the owner's documents and
model-backed task planning. Every response carries an X-Request-ID header and
errors use the shape {"error": {"code", "message", "details", "request_id"}}.
""".strip()

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class SlidingWindowLimiter:
    """Bound expensive inference requests per public visitor in one Mini process."""

    def __init__(self, limit: int, window_seconds: float = 60.0, max_clients: int = 4096):
        self.limit = limit
        self.window_seconds = window_seconds
        self.max_clients = max_clients
        self._requests: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def reserve(self, client: str, now: float | None = None) -> float | None:
        current = time.monotonic() if now is None else now
        cutoff = current - self.window_seconds
        with self._lock:
            expired_clients = []
            for key, entries in self._requests.items():
                while entries and entries[0] <= cutoff:
                    entries.popleft()
                if not entries:
                    expired_clients.append(key)
            for key in expired_clients:
                self._requests.pop(key, None)
            entries = self._requests.setdefault(client, deque())
            if len(entries) >= self.limit:
                return max(1.0, entries[0] + self.window_seconds - current)
            entries.append(current)
            if len(self._requests) > self.max_clients:
                oldest = min(self._requests, key=lambda key: self._requests[key][0])
                if oldest != client:
                    self._requests.pop(oldest, None)
            return None


def _host_from_header(value: str) -> str:
    if not value:
        return ""
    try:
        return (urlsplit(f"//{value}").hostname or "").lower()
    except ValueError:
        return ""


def _error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": {}}},
    )


def create_app(settings: Settings | None = None, *, studio_dir: Path | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(
        settings.log_level,
        json_output=settings.log_json,
        config_file=settings.log_config_file,
    )
    settings.ensure_directories()

    registry = ModelRegistry(settings.database_path)
    catalog = load_catalog()
    backend, backend_reason = build_backend()
    manager = ModelManager(settings, registry=registry, catalog=catalog)
    engine = InferenceEngine(settings, manager, backend)
    if backend_reason:
        logger.warning("Inference backend unavailable: %s", backend_reason)
    # Keep the engine attached even when the optional runtime is missing. A
    # load request must fail honestly instead of marking verified files as a
    # loaded, inference-ready model.
    manager.loader = engine
    sessions = SessionManager(
        store=SQLiteSessionStore(settings.session_database_path), settings=settings
    )
    conversations = ConversationManager(sessions=sessions, settings=settings)
    if backend_reason is None:
        conversations.bind(engine_generator(engine), engine_streamer(engine))
    else:
        logger.warning("Conversation generation disabled: no inference backend on this machine")
    memory = MemoryManager(SQLiteMemoryStore(settings.memory_database_path))
    knowledge = KnowledgeManager.from_settings(settings)
    tools = ToolManager(settings, knowledge=knowledge)
    training = TrainingManager(settings)
    evaluation = EvaluationManager(settings, engine=engine, model_manager=manager)
    tasks = TaskService(settings, engine=engine)
    studio_path = Path(studio_dir) if studio_dir is not None else STUDIO_DIR

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.started_at = time.time()
        application.state.token = None
        registry.initialize()
        registry.sync_catalog(catalogue_records(catalog))
        application.state.manager.reconcile_runtime()
        discovered = registry.sync_from_directory(settings.model_directory, recursive=True)
        if settings.require_token:
            application.state.token = read_or_create_token(settings.token_path)
            if (
                settings.inference_api_key
                and application.state.token == settings.inference_api_key.get_secret_value()
            ):
                raise RuntimeError("Studio and chat must have different credentials")
            if application.state.token is None:
                logger.error(
                    "Token authentication is enabled but %s could not be read or "
                    "created; every API request will be rejected",
                    settings.token_path,
                )
        if settings.startup_model:
            # Never download weights implicitly. Fail visibly on a missing or unapproved model.
            manager.load(settings.startup_model)
        logger.info(
            "%s v%s starting (%s); %d local model file(s) in %s",
            settings.app_name,
            __version__,
            settings.environment,
            discovered,
            settings.model_directory,
        )
        try:
            yield
        finally:
            tasks.shutdown()
            if settings.startup_model and manager.loaded_model:
                manager.unload(manager.loaded_model.model_id)
            logger.info("%s stopped", settings.app_name)

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.registry = registry
    app.state.catalog = catalog
    app.state.manager = manager
    app.state.engine = engine
    app.state.inference_cancellations = {}
    app.state.inference_cancellations_lock = threading.Lock()
    app.state.inference_limiter = SlidingWindowLimiter(settings.inference_requests_per_minute)
    app.state.sessions = sessions
    app.state.conversations = conversations
    app.state.memory = memory
    app.state.knowledge = knowledge
    app.state.tools = tools
    app.state.training = training
    app.state.evaluation = evaluation
    app.state.task_service = tasks
    app.state.studio_dir = studio_path

    register_exception_handlers(app)

    @app.middleware("http")
    async def local_access_guard(request: Request, call_next):
        """Use separate credentials for management and inference-only requests."""
        host = _host_from_header(request.headers.get("host", ""))
        if host not in settings.allowed_hosts:
            return _error(421, "invalid_host", f"Host header not allowed: {host or '(missing)'}")

        origin = request.headers.get("origin")
        if origin is not None and not origin_is_allowed(
            origin, request.headers.get("host", ""), settings
        ):
            return _error(403, "invalid_origin", "Cross-origin requests are not allowed")
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
            if fetch_site == "cross-site" and origin is None:
                return _error(403, "invalid_origin", "Cross-site requests are not allowed")

        if request.url.path.startswith(("/api/", "/v1/")):
            body_limit = settings.max_request_bytes
            if (
                request.method == "POST"
                and request.url.path.rstrip("/") == "/api/v1/knowledge/documents"
            ):
                body_limit = max(body_limit, settings.knowledge_max_upload_bytes + 1_048_576)
            if (
                request.method == "POST"
                and request.url.path.rstrip("/") == "/api/v1/training/datasets"
            ):
                body_limit = max(body_limit, settings.training_max_dataset_bytes + 1_048_576)
            if (
                request.method == "POST"
                and request.url.path.rstrip("/") == "/api/v1/evaluation/datasets"
            ):
                body_limit = max(body_limit, settings.evaluation_max_dataset_bytes + 1_048_576)
            length_header = request.headers.get("content-length")
            if length_header is not None:
                try:
                    length = int(length_header)
                except ValueError:
                    return _error(400, "invalid_content_length", "Invalid Content-Length header")
                if length > body_limit:
                    return _error(
                        413,
                        "request_too_large",
                        f"Request body exceeds {body_limit} bytes",
                    )

            expected = getattr(app.state, "token", None)
            if request.url.path.startswith("/v1/"):
                if not settings.inference_api_key:
                    return _error(404, "not_found", "Chat service is disabled")
                expected = settings.inference_api_key.get_secret_value()
            if settings.require_token or request.url.path.startswith("/v1/"):
                provided = extract_bearer(request)
                if (
                    not expected
                    or not provided
                    or not hmac.compare_digest(provided.encode(), expected.encode())
                ):
                    return _error(
                        401, "authentication_required", "A valid bearer token is required"
                    )
            if request.url.path.startswith("/v1/"):
                visitor = request.headers.get("cf-connecting-ip", "").strip()
                if not visitor and request.client:
                    visitor = request.client.host
                retry_after = app.state.inference_limiter.reserve(visitor or "unknown")
                if retry_after is not None:
                    response = _error(429, "rate_limited", "Inference request limit reached")
                    response.headers["Retry-After"] = str(int(retry_after + 0.999))
                    return response

        return await call_next(request)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """Attach a request id, enforce the request timeout and log the outcome."""
        incoming = request.headers.get("x-request-id", "").strip()
        request_id = incoming if REQUEST_ID_PATTERN.fullmatch(incoming) else uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        status_code = 500
        try:
            if request.url.path.startswith(("/api/", "/v1/")):
                try:
                    response = await asyncio.wait_for(
                        call_next(request), timeout=settings.request_timeout_seconds
                    )
                except TimeoutError:
                    logger.warning(
                        "request timed out request_id=%s method=%s path=%s timeout_s=%g",
                        request_id,
                        request.method,
                        request.url.path,
                        settings.request_timeout_seconds,
                    )
                    response = _error(
                        504,
                        "request_timeout",
                        f"Request exceeded {settings.request_timeout_seconds:g} seconds",
                    )
            else:
                response = await call_next(request)
            status_code = response.status_code
        finally:
            logger.info(
                "request completed request_id=%s method=%s path=%s status=%d latency_ms=%.1f",
                request_id,
                request.method,
                request.url.path,
                status_code,
                (time.perf_counter() - started) * 1000.0,
            )
        apply_security_headers(response, request.url.path)
        response.headers["X-Request-ID"] = request_id
        return response

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID", "X-Generation-ID"],
            allow_credentials=False,
        )

    app.include_router(public_routes.health_router)
    app.include_router(public_routes.router)
    app.include_router(task_routes.router)
    app.include_router(system_routes.router)
    app.include_router(runtime_routes.router)
    app.include_router(model_routes.router)
    app.include_router(inference_routes.router)
    if settings.inference_api_key:
        app.include_router(completions.router)
    app.include_router(conversation_routes.router)
    app.include_router(memory_routes.router)
    app.include_router(knowledge_routes.router)
    app.include_router(tool_routes.router)
    app.include_router(training_routes.router)
    app.include_router(evaluation_routes.router)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def studio(request: Request) -> HTMLResponse:
        page = (studio_path / "index.html").read_text(encoding="utf-8")
        token = getattr(app.state, "token", None) if settings.require_token else None
        # Never disclose the API token in a remotely accessible Studio page.
        if (
            token
            and not settings.inference_api_key
            and not settings.allow_non_local_bind
            and is_loopback_host(settings.host)
            and request.client
            and is_loopback_host(request.client.host)
            and is_loopback_host(request.url.hostname or "")
        ):
            safe_token = html_escape(str(token), quote=True)
            page = page.replace(TOKEN_PLACEHOLDER, f'name="mie-token" content="{safe_token}"')
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    for mount_name in ("css", "js", "assets"):
        directory = studio_path / mount_name
        if directory.is_dir():
            app.mount(f"/{mount_name}", StaticFiles(directory=directory), name=mount_name)

    return app
