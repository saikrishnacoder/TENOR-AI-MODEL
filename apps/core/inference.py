"""Wiring between Django settings and the Django-free inference package."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from django.conf import settings

from inference.base import Backend, Embedder, InferenceError
from inference.registry import InferenceConfig, get_backend, get_embedder, registry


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


@lru_cache(maxsize=1)
def platform_inference_config() -> InferenceConfig:
    model = resolve_local_model(settings.AI_DEFAULT_MODEL, settings.AI_MODEL_DIR)
    embedding = resolve_local_model(settings.AI_EMBEDDING_MODEL, settings.AI_MODEL_DIR)
    local_weights = model != settings.AI_DEFAULT_MODEL or embedding != settings.AI_EMBEDDING_MODEL
    return InferenceConfig(
        backend=settings.AI_DEFAULT_BACKEND,
        model=model,
        revision=settings.AI_MODEL_REVISION,
        ollama_url=settings.AI_OLLAMA_URL,
        openai_compat_url=settings.AI_OPENAI_COMPAT_URL,
        openai_compat_key=settings.AI_OPENAI_COMPAT_KEY,
        hf_cache=None if local_weights else str(settings.AI_HF_CACHE),
        embedding_model=embedding,
        embedding_backend=getattr(settings, "AI_EMBEDDING_BACKEND", "auto"),
    )


def config_for(backend: str | None = None, model: str | None = None) -> InferenceConfig:
    base = platform_inference_config()
    return InferenceConfig(
        backend=backend or base.backend,
        model=resolve_local_model(model, settings.AI_MODEL_DIR) if model else base.model,
        revision=base.revision,
        ollama_url=base.ollama_url,
        openai_compat_url=base.openai_compat_url,
        openai_compat_key=base.openai_compat_key,
        hf_cache=base.hf_cache,
        embedding_model=base.embedding_model,
        embedding_backend=base.embedding_backend,
    )


def backend_for(backend: str | None = None, model: str | None = None) -> Backend:
    return get_backend(config_for(backend, model))


def embedder_for(model: str | None = None) -> Embedder:
    return get_embedder(config_for(model=model))


def reset_backends() -> None:
    registry().reset()
    platform_inference_config.cache_clear()


__all__ = [
    "InferenceError",
    "backend_for",
    "config_for",
    "embedder_for",
    "platform_inference_config",
    "reset_backends",
    "resolve_local_model",
]
