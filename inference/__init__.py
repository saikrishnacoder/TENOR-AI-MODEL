"""Django-free inference layer.

Nothing inside this package imports Django: it can be embedded, run from a
script, or hosted separately (Ollama, llama.cpp or vLLM) and reached over HTTP.
"""
from __future__ import annotations

from .base import (
    ChatMessage,
    ChatResult,
    Generation,
    InferenceError,
    ModelInfo,
    Usage,
)
from .registry import BackendRegistry, InferenceConfig, get_backend, get_embedder

__all__ = [
    "BackendRegistry",
    "ChatMessage",
    "ChatResult",
    "Generation",
    "InferenceConfig",
    "InferenceError",
    "ModelInfo",
    "Usage",
    "get_backend",
    "get_embedder",
]
