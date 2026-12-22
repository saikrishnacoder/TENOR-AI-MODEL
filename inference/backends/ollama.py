"""Ollama backend: talks to a local Ollama server over HTTP."""
from __future__ import annotations

from typing import Sequence

import httpx

from ..base import ChatMessage, Generation, InferenceError, ModelInfo, Usage, coerce_messages, count_tokens_roughly


class OllamaBackend:
    name = "ollama"

    def __init__(self, model_name: str, base_url: str = "http://127.0.0.1:11434", timeout: float = 180.0) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        stop: Sequence[str] | None = None,
    ) -> Generation:
        payload = {
            "model": self.model_name,
            "messages": [m.as_dict() for m in coerce_messages(messages)],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if stop:
            payload["options"]["stop"] = list(stop)
        try:
            response = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            raise InferenceError(f"Ollama request failed: {exc}") from exc
        text = (data.get("message") or {}).get("content", "")
        prompt_tokens = int(data.get("prompt_eval_count") or count_tokens_roughly(" ".join(m.content for m in messages)))
        completion_tokens = int(data.get("eval_count") or count_tokens_roughly(text))
        return Generation(
            text=text.strip(),
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
            model=self.model_name,
            backend=self.name,
        )

    def info(self) -> ModelInfo:
        return ModelInfo(name=self.model_name, backend=self.name, context_window=8192)
