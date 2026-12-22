"""Local embedding models behind one small interface.

``HashingEmbedder`` is the dependency-free default: signed feature hashing over
word unigrams, word bigrams and character four-grams, L2-normalised. It works
on CPU with no model download. ``LlamaCppEmbedder`` uses a real GGUF embedding
model through ``llama-cpp-python`` when the runtime and model are installed.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from collections import Counter
from contextlib import suppress
from pathlib import Path
from typing import Protocol, runtime_checkable

from mie.core.exceptions import EmbeddingError
from mie.knowledge.text import STOPWORDS, normalize_text, raw_tokens

logger = logging.getLogger("mie.knowledge.embeddings")

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


@runtime_checkable
class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def backend(self) -> str: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _l2_normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 1e-12:
        return vector
    return [value / norm for value in vector]


class HashingEmbedder:
    """Deterministic local feature-hashing embedder (no downloads, CPU only)."""

    def __init__(self, dimension: int = 384) -> None:
        if dimension < 64:
            raise ValueError("dimension must be at least 64")
        self._dimension = int(dimension)
        self._model_id = f"mie-hash-ngram-v1-{self._dimension}"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def backend(self) -> str:
        return "hashing"

    def _features(self, text: str) -> Counter[tuple[str, float]]:
        normalised = normalize_text(text)
        words = [word for word in _WORD_RE.findall(normalised) if len(word) > 1 or word.isdigit()]
        weighted_tokens = [word for word in words if word not in STOPWORDS]
        features: Counter[tuple[str, float]] = Counter()
        for word in weighted_tokens:
            features[("w:" + word, 1.0)] += 1
        for left, right in zip(weighted_tokens, weighted_tokens[1:], strict=False):
            features[("b:" + left + " " + right, 1.5)] += 1
        for word in raw_tokens(text):
            if len(word) < 4:
                continue
            padded = f"^{word}$"
            for index in range(len(padded) - 3):
                features[("c:" + padded[index : index + 4], 0.35)] += 1
        return features

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        for (feature, weight), count in self._features(text).items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self._dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            magnitude = weight * (1.0 + math.log(count))
            vector[index] += sign * magnitude
        if not any(vector):
            # Keep a valid unit vector for empty/noise input instead of NaN.
            vector[0] = 1.0
        return _l2_normalise(vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class LlamaCppEmbedder:
    """Optional neural embeddings through a local GGUF model via llama.cpp."""

    def __init__(self, model_path: Path, *, threads: int = 0, n_ctx: int = 2048) -> None:
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise EmbeddingError("Embedding model file does not exist", model_path=str(path))
        self._path = path
        self._threads = threads
        self._n_ctx = n_ctx
        self._model: object | None = None
        self._dimension: int | None = None
        self._lock = threading.RLock()
        self._model_id = f"llamacpp-{path.stem}"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def backend(self) -> str:
        return "llama_cpp"

    @property
    def dimension(self) -> int:
        with self._lock:
            self._ensure_loaded()
            assert self._dimension is not None
            return self._dimension

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from llama_cpp import Llama  # noqa: PLC0415 - optional runtime
        except ImportError as exc:
            raise EmbeddingError(
                "llama-cpp-python is not installed; install the CPU/GPU extra or use "
                "MIE_EMBEDDING_BACKEND=hashing"
            ) from exc
        kwargs: dict[str, object] = {
            "model_path": str(self._path),
            "embedding": True,
            "n_ctx": self._n_ctx,
            "verbose": False,
        }
        if self._threads > 0:
            kwargs["n_threads"] = self._threads
        try:
            self._model = Llama(**kwargs)
            probe = self._raw_embed("dimension probe")
        except Exception as exc:  # noqa: BLE001 - llama.cpp raises RuntimeError variants
            self._model = None
            raise EmbeddingError(f"Embedding model could not be loaded: {exc}") from exc
        if not probe:
            raise EmbeddingError("Embedding model returned an empty vector")
        self._dimension = len(probe)

    def _raw_embed(self, text: str) -> list[float]:
        assert self._model is not None
        try:
            embed = getattr(self._model, "embed", None)
            if callable(embed):
                result = embed(text)
                if result and isinstance(result[0], (list, tuple)):
                    vector = list(result[0])
                else:
                    vector = list(result)
                return [float(value) for value in vector]
            result = self._model.create_embedding(text)  # type: ignore[attr-defined]
            data = result.get("data") if isinstance(result, dict) else None
            if not data:
                raise EmbeddingError("Embedding model returned no data")
            return [float(value) for value in data[0]["embedding"]]
        except EmbeddingError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"Embedding failed: {exc}") from exc

    def _embed_one(self, text: str) -> list[float]:
        with self._lock:
            self._ensure_loaded()
            return _l2_normalise(self._raw_embed(text))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    def close(self) -> None:
        with self._lock:
            model = self._model
            self._model = None
            close = getattr(model, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 - best effort cleanup
                    logger.warning("Embedding model close failed", exc_info=True)

    def __del__(self) -> None:  # pragma: no cover - best effort at interpreter exit
        with suppress(Exception):
            self.close()


def build_embedder(
    *,
    backend: str = "auto",
    model_path: Path | None = None,
    dimensions: int = 384,
    threads: int = 0,
) -> Embedder:
    """Build the configured local embedder, falling back only in ``auto`` mode."""
    choice = backend.strip().lower()
    if choice == "hashing":
        return HashingEmbedder(dimensions)
    if choice == "llama_cpp":
        if model_path is None:
            raise EmbeddingError("embedding_model_path is required for llama_cpp embeddings")
        return LlamaCppEmbedder(model_path, threads=threads)
    if choice != "auto":
        raise EmbeddingError(f"Unknown embedding backend: {backend}")
    if model_path is not None:
        try:
            import llama_cpp  # noqa: F401, PLC0415 - probe optional runtime
        except ImportError:
            logger.warning(
                "embedding_model_path is set but llama-cpp-python is unavailable; "
                "using the hashing embedder"
            )
        else:
            try:
                return LlamaCppEmbedder(model_path, threads=threads)
            except EmbeddingError:
                logger.warning(
                    "Configured GGUF embedding model could not be loaded; falling back to hashing",
                    exc_info=True,
                )
    return HashingEmbedder(dimensions)
