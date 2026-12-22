"""OpenAI-compatible backend used by llama.cpp server, vLLM and similar."""
from __future__ import annotations

from typing import Sequence

import httpx

from ..base import ChatMessage, Generation, InferenceError, ModelInfo, Usage, coerce_messages


class OpenAICompatibleBackend:
    name = "openai_compatible"

    def __init__(self, model_name: str, base_url: str, api_key: str = "", timeout: float = 180.0) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        self.api_key = api_key
        self.timeout = timeout

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        stop: Sequence[str] | None = None,
    ) -> Generation:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model_name,
            "messages": [m.as_dict() for m in coerce_messages(messages)],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if stop:
            payload["stop"] = list(stop)
        try:
            response = httpx.post(
                f"{self.base_url}/v1/chat/completions", json=payload, headers=headers, timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            raise InferenceError(f"OpenAI-compatible request failed: {exc}") from exc
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return Generation(
            text=(choice.get("message") or {}).get("content", "").strip(),
            usage=Usage(
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
            ),
            model=data.get("model") or self.model_name,
            backend=self.name,
            stop_reason=choice.get("finish_reason") or "stop",
        )

    def info(self) -> ModelInfo:
        return ModelInfo(name=self.model_name, backend=self.name)
