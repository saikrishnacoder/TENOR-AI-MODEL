"""Embedding providers: sentence-transformers when available, hashing otherwise.

Both return L2-normalised vectors, so cosine similarity is a dot product.
The hashing embedder is a real (if lexical) vector model built on feature
hashing; it keeps retrieval working on machines without model weights.
"""
from __future__ import annotations

import hashlib
import math
import threading
from typing import Sequence

import numpy as np


class HashingEmbedder:
    name = "hashing"
    dimensions = 384

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _features(self, text: str) -> list[str]:
        tokens = [t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split() if t]
        bigrams = [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        return tokens + bigrams

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vector = np.zeros(self.dimensions, dtype=np.float32)
            for feature in self._features(text):
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimensions
                sign = 1.0 if digest[4] & 1 else -1.0
                vector[index] += sign
            norm = float(np.linalg.norm(vector))
            out.append((vector / norm).tolist() if norm else vector.tolist())
        return out


class SentenceTransformerEmbedder:
    name = "sentence-transformers"
    dimensions = 384

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name, cache_folder=self.cache_dir, device="cpu")
                self.dimensions = int(self._model.get_sentence_embedding_dimension())
            return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(list(texts), normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        return [np.asarray(v, dtype=np.float32).tolist() for v in vectors]


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not denom:
        return 0.0
    return float(np.dot(a, b) / denom)


def embed_into_threads(texts: Sequence[str], embedder, threads: int = 4) -> list[list[float]]:
    """Batch helper for long documents (keeps memory flat)."""
    results: list[list[float]] = []
    chunk = max(1, math.ceil(len(texts) / max(1, threads)))
    for start in range(0, len(texts), chunk):
        results.extend(embedder.embed(list(texts[start : start + chunk])))
    return results
