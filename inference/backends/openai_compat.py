"""OpenAI-compatible backend used by llama.cpp server, vLLM and similar."""
from __future__ import annotations

from typing import Sequence

import httpx

from ..base import ChatMessage, Generation, InferenceError, InferenceRateLimited, ModelInfo, Usage, coerce_messages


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
                f"{self.base_url}/v1/chat/completions", json=payload, headers=headers,
                timeout=httpx.Timeout(self.timeout, connect=min(5, self.timeout)),
            )
            if response.status_code == 429:
                retry = response.headers.get("Retry-After", "")
                seconds = int(retry) if retry.isascii() and retry.isdecimal() and len(retry) <= 5 else 60
                raise InferenceRateLimited(max(1, seconds))
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            return Generation(
                text=choice["message"]["content"].strip(),
                usage=Usage(
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                ),
                model=data.get("model") or self.model_name,
                backend=self.name,
                stop_reason=choice.get("finish_reason") or "stop",
            )
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise InferenceError(f"OpenAI-compatible request failed: {exc}") from exc
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise InferenceError("The inference server returned an invalid response") from exc

    def info(self) -> ModelInfo:
        return ModelInfo(name=self.model_name, backend=self.name)

    def model_ready(self) -> bool:
        """Check the configured model without generating tokens."""
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            response = httpx.get(f"{self.base_url}/v1/models", headers=headers, timeout=2.0)
            response.raise_for_status()
            models = response.json()["data"]
            return isinstance(models, list) and any(
                isinstance(item, dict) and item.get("id") == self.model_name for item in models
            )
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError):
            return False
