"""Backend selection and caching."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, replace

from .base import Backend, Embedder, InferenceError
from .backends.fake import ScriptedBackend
from .backends.ollama import OllamaBackend
from .backends.openai_compat import OpenAICompatibleBackend
from .backends.transformers_backend import TransformersBackend
from .embeddings import HashingEmbedder, SentenceTransformerEmbedder

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceConfig:
    backend: str = "transformers"
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: str = "main"
    ollama_url: str = "http://127.0.0.1:11434"
    openai_compat_url: str = ""
    openai_compat_key: str = ""
    hf_cache: str | None = None
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_backend: str = "sentence-transformers"  # auto | sentence-transformers | hashing


class BackendRegistry:
    """Builds and caches backends per (backend, model) pair."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._backends: dict[str, Backend] = {}
        self._embedders: dict[str, Embedder] = {}

    def backend(self, config: InferenceConfig) -> Backend:
        key = f"{config.backend}:{config.model}:{config.ollama_url}:{config.openai_compat_url}"
        with self._lock:
            if key not in self._backends:
                self._backends[key] = self._build(config)
            return self._backends[key]

    def _build(self, config: InferenceConfig) -> Backend:
        if config.backend == "ollama":
            return OllamaBackend(config.model, base_url=config.ollama_url)
        if config.backend == "openai_compatible":
            if not config.openai_compat_url:
                raise InferenceError("AI_OPENAI_COMPAT_URL is not configured")
            return OpenAICompatibleBackend(config.model, config.openai_compat_url, config.openai_compat_key)
        if config.backend == "scripted":
            return ScriptedBackend()
        if config.backend == "transformers":
            return TransformersBackend(config.model, revision=config.revision, cache_dir=config.hf_cache)
        raise InferenceError(f"Unknown inference backend: {config.backend}")

    def embedder(self, config: InferenceConfig) -> Embedder:
        key = f"{config.embedding_backend}:{config.embedding_model}"
        with self._lock:
            if key in self._embedders:
                return self._embedders[key]
            embedder = None
            if config.embedding_backend in {"auto", "sentence-transformers"}:
                try:
                    embedder = SentenceTransformerEmbedder(config.embedding_model, config.hf_cache)
                    embedder.embed(["warmup"])
                except Exception as exc:  # pragma: no cover - depends on weights
                    if config.embedding_backend == "sentence-transformers":
                        raise InferenceError(
                            f"sentence-transformers model unavailable: {exc}"
                        ) from exc
                    logger.warning("falling back to hashing embeddings: %s", exc)
                    embedder = None
            if embedder is None:
                embedder = HashingEmbedder()
            self._embedders[key] = embedder
            return embedder

    def reset(self) -> None:
        with self._lock:
            self._backends.clear()
            self._embedders.clear()


_REGISTRY = BackendRegistry()


def registry() -> BackendRegistry:
    return _REGISTRY


def get_backend(config: InferenceConfig) -> Backend:
    return _REGISTRY.backend(config)


def get_embedder(config: InferenceConfig) -> Embedder:
    return _REGISTRY.embedder(config)


def with_model(config: InferenceConfig, model: str, backend: str | None = None) -> InferenceConfig:
    return replace(config, model=model, backend=backend or config.backend)


__all__ = [
    "BackendRegistry",
    "InferenceConfig",
    "get_backend",
    "get_embedder",
    "registry",
    "with_model",
]
