"""Wiring between Django settings and the Django-free inference package."""
from __future__ import annotations

from pathlib import Path

from django.conf import settings

from inference.base import Backend, Embedder, InferenceError
from inference.backends.openai_compat import OpenAICompatibleBackend
from inference.registry import InferenceConfig, get_backend, get_embedder, registry

from .model_policy import policy_enabled, selection_errors, service_errors


def resolve_local_model(name: str, model_dir: Path | None = None) -> str:
    """Prefer a local weights directory over a Hub id.

    ``data/models/<last-path-segment>`` (or an absolute directory) wins, which
    keeps inference fully offline once weights are downloaded.
    """
    if not name:
        return name
    direct = Path(name)
    if direct.is_dir() and (direct / "config.json").exists():
        return str(direct)
    if model_dir:
        candidate = Path(model_dir) / name.rstrip("/").split("/")[-1]
        if (candidate / "config.json").exists():
            return str(candidate)
    return name


def platform_inference_config() -> InferenceConfig:
    return config_for()


def config_for(backend: str | None = None, model: str | None = None) -> InferenceConfig:
    errors = selection_errors(backend, model)
    if errors:
        raise InferenceError(" ".join(errors.values()))
    backend = backend or settings.AI_DEFAULT_BACKEND
    requested = model or settings.AI_DEFAULT_MODEL
    # An API provider expects its own model ID even when a local checkpoint
    # happens to have the same name. Never send local paths to a remote backend.
    model = resolve_local_model(requested, settings.AI_MODEL_DIR) if backend == "transformers" else requested
    embedding = resolve_local_model(settings.AI_EMBEDDING_MODEL, settings.AI_MODEL_DIR)
    local_weights = model != requested or embedding != settings.AI_EMBEDDING_MODEL
    return InferenceConfig(
        backend=backend,
        model=model,
        revision=settings.AI_MODEL_REVISION,
        ollama_url=settings.AI_OLLAMA_URL,
        openai_compat_url=settings.AI_OPENAI_COMPAT_URL,
        openai_compat_key=settings.AI_OPENAI_COMPAT_KEY,
        hf_cache=None if local_weights else str(settings.AI_HF_CACHE),
        embedding_model=embedding,
        embedding_backend=getattr(settings, "AI_EMBEDDING_BACKEND", "auto"),
    )


def backend_for(backend: str | None = None, model: str | None = None) -> Backend:
    if (policy_enabled() or settings.AI_LOCAL_ONLY) and (errors := service_errors()):
        raise InferenceError(" ".join(errors))
    return get_backend(config_for(backend, model))


def embedder_for(model: str | None = None) -> Embedder:
    return get_embedder(config_for(model=model))


def inference_readiness() -> str:
    if settings.AI_LOCAL_ONLY:
        return "local_only"
    if selection_errors() or service_errors():
        return "unconfigured"
    if settings.AI_DEFAULT_BACKEND != "openai_compatible":
        return "not_checked"
    backend = OpenAICompatibleBackend(
        settings.AI_DEFAULT_MODEL, settings.AI_OPENAI_COMPAT_URL, settings.AI_OPENAI_COMPAT_KEY,
    )
    return "ready" if backend.model_ready() else "unavailable"


def reset_backends() -> None:
    registry().reset()


__all__ = [
    "InferenceError",
    "backend_for",
    "config_for",
    "embedder_for",
    "platform_inference_config",
    "reset_backends",
    "resolve_local_model",
]
