"""llama.cpp backend: real local GGUF inference through llama-cpp-python.

The runtime is imported lazily so the rest of the package works without it;
when it is missing the backend reports itself unavailable and the API returns
``backend_unavailable`` instead of pretending to generate.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from mie.core.exceptions import (
    BackendOutOfMemoryError,
    BackendUnavailableError,
    InferenceCancelledError,
    InferenceError,
    ModelBusyError,
    ModelNotLoadedError,
)
from mie.inference.types import (
    FinishReason,
    GenerationOptions,
    GenerationResult,
    StreamChunk,
    TokenStats,
)
from mie.models.schemas import ModelConfig

logger = logging.getLogger("mie.inference.llamacpp")

MODEL_SUFFIXES = (".gguf",)
_MEMORY_HINTS = (
    "out of memory",
    "not enough memory",
    "failed to allocate",
    "bad_alloc",
    "cuda_error_out_of_memory",
    "cannot allocate",
)


def _llama_cpp() -> Any:
    try:
        import llama_cpp  # noqa: PLC0415 — imported lazily on purpose
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise BackendUnavailableError(
            "the llama.cpp runtime (llama-cpp-python) is not installed",
            package="llama-cpp-python",
        ) from exc
    return llama_cpp


class LlamaTokenizer:
    """Counts tokens through the loaded model's own tokenizer."""

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._llm.tokenize(text.encode("utf-8"), add_bos=False, special=False))

    def count_message(self, text: str) -> int:
        return self.count(text)


class LlamaCppBackend:
    """One loaded model at a time, CPU or GPU-offloaded GGUF inference."""

    name = "llama.cpp"
    weights_in_memory = True

    def __init__(self) -> None:
        self._llm: Any | None = None
        self._tokenizer: LlamaTokenizer | None = None
        self._model_id: str | None = None
        self._device: str = "cpu"

    # ---- availability ----------------------------------------------------
    def availability(self) -> tuple[bool, str | None]:
        try:
            llama_cpp = _llama_cpp()
        except BackendUnavailableError as exc:
            return False, exc.message
        return True, f"llama-cpp-python {llama_cpp.__version__}"

    def supports_gpu_offload(self) -> bool:
        try:
            llama_cpp = _llama_cpp()
        except BackendUnavailableError:  # pragma: no cover - depends on the machine
            return False
        return bool(llama_cpp.llama_supports_gpu_offload())

    # ---- loading ---------------------------------------------------------
    def is_loaded(self) -> bool:
        return self._llm is not None

    def count_tokens(self, text: str) -> int:
        """Count with the loaded model's tokenizer, for context budgeting."""
        if not text:
            return 0
        if self._tokenizer is None:
            raise InferenceError("load a model before counting tokens with it")
        return self._tokenizer.count_message(text)

    def loaded_model(self) -> str | None:
        return self._model_id

    def _select_file(self, model_path: Path) -> Path:
        if model_path.is_file():
            return model_path
        files = sorted(
            path
            for path in model_path.rglob("*")
            if path.is_file() and path.suffix.lower() in MODEL_SUFFIXES
        )
        if not files:
            raise InferenceError(f"no .gguf file found under {model_path}", model_id=self._model_id)
        return max(files, key=lambda path: path.stat().st_size)

    def load(
        self, model_id: str, model_path: Path, config: ModelConfig, *, device: str = "cpu"
    ) -> str:
        if self._llm is not None:
            raise ModelBusyError(
                f"unload {self._model_id!r} before loading {model_id!r}",
                model_id=model_id,
                loaded=self._model_id,
            )
        llama_cpp = _llama_cpp()
        weights = self._select_file(model_path)
        kwargs: dict[str, Any] = {
            "model_path": str(weights),
            "n_ctx": config.context_length,
            "n_threads": config.threads,
            "n_gpu_layers": config.gpu_layers if device == "cuda" else 0,
            "verbose": False,
        }
        started = time.perf_counter()
        try:
            llm = llama_cpp.Llama(**kwargs)
        except Exception as exc:
            raise self._translate(exc, model_id, stage="load") from exc
        load_ms = (time.perf_counter() - started) * 1000
        self._llm = llm
        self._tokenizer = LlamaTokenizer(llm)
        self._model_id = model_id
        self._device = device
        logger.info(
            "Loaded %s on %s in %.0f ms (%s)",
            model_id,
            device,
            load_ms,
            weights.name,
        )
        return f"llama.cpp:{device}"

    def unload(self) -> None:
        if self._llm is None:
            return
        self._llm.close()
        self._llm = None
        self._tokenizer = None
        self._model_id = None
        self._device = "cpu"

    # ---- generation ------------------------------------------------------
    def _require_loaded(self) -> Any:
        if self._llm is None:
            raise ModelNotLoadedError("load a model before generating")
        return self._llm

    def _messages(self, prompt: str, system_prompt: str | None) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _translate(self, exc: Exception, model_id: str | None, *, stage: str) -> InferenceError:
        detail = str(exc) or exc.__class__.__name__
        lowered = detail.lower()
        if any(hint in lowered for hint in _MEMORY_HINTS):
            return BackendOutOfMemoryError(
                f"the runtime ran out of memory during {stage}",
                model_id=model_id,
                detail=detail,
                stage=stage,
            )
        return InferenceError(
            f"inference failed during {stage}: {detail}",
            model_id=model_id,
            stage=stage,
        )

    @staticmethod
    def _finish_reason(reason: Any) -> FinishReason:
        if reason == "length":
            return "length"
        if reason == "stop":
            return "stop"
        return "stop"

    def _stats(
        self,
        started: float,
        first_token: float | None,
        prompt_text: str,
        completion_text: str,
        usage: dict[str, Any] | None,
        usage_source: str,
    ) -> TokenStats:
        duration_ms = (time.perf_counter() - started) * 1000
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        if usage:
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            usage_source = "llama.cpp"
        if prompt_tokens is None and self._tokenizer is not None:
            prompt_tokens = self._tokenizer.count(prompt_text)
        if completion_tokens is None and self._tokenizer is not None and completion_text:
            completion_tokens = self._tokenizer.count(completion_text)
        total = None
        if prompt_tokens is not None and completion_tokens is not None:
            total = prompt_tokens + completion_tokens
        tps = (
            completion_tokens / (duration_ms / 1000)
            if completion_tokens and duration_ms > 0
            else None
        )
        return TokenStats(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total,
            duration_ms=round(duration_ms, 1),
            time_to_first_token_ms=(
                round((first_token - started) * 1000, 1) if first_token is not None else None
            ),
            tokens_per_second=round(tps, 1) if tps is not None else None,
            usage_source=usage_source,
        )

    def _sampling(self, options: GenerationOptions) -> dict[str, Any]:
        return {
            "max_tokens": options.max_tokens,
            "temperature": options.temperature,
            "top_p": options.top_p,
            "repeat_penalty": options.repetition_penalty,
            "stop": options.stop or None,
            "seed": options.seed if options.seed >= 0 else None,
        }

    def generate(
        self,
        prompt: str | list[dict[str, str]],
        options: GenerationOptions,
        *,
        system_prompt: str | None = None,
        cancel: threading.Event | None = None,
    ) -> GenerationResult:
        llm = self._require_loaded()
        if cancel is not None and cancel.is_set():
            raise InferenceCancelledError(
                "generation cancelled before it started", model_id=self._model_id
            )
        messages = prompt if isinstance(prompt, list) else self._messages(prompt, system_prompt)
        started = time.perf_counter()
        try:
            response = llm.create_chat_completion(
                messages=messages, stream=False, **self._sampling(options)
            )
        except Exception as exc:
            raise self._translate(exc, self._model_id, stage="generation") from exc
        choice = (response.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        finish = self._finish_reason(choice.get("finish_reason"))
        usage = response.get("usage") or None
        prompt_text = "\n".join(item["content"] for item in messages)
        stats = self._stats(started, started, prompt_text, text, usage, "tokenizer")
        return GenerationResult(
            model_id=self._model_id or "",
            text=text,
            finish_reason=finish,
            stats=stats,
            device=self._device,  # type: ignore[arg-type]
        )

    def stream(
        self,
        prompt: str,
        options: GenerationOptions,
        *,
        system_prompt: str | None = None,
        cancel: threading.Event | None = None,
    ) -> Iterator[StreamChunk]:
        llm = self._require_loaded()
        if cancel is not None and cancel.is_set():
            raise InferenceCancelledError(
                "generation cancelled before it started", model_id=self._model_id
            )
        messages = self._messages(prompt, system_prompt)
        started = time.perf_counter()
        first_token: float | None = None
        pieces: list[str] = []
        index = 0
        finish: FinishReason = "stop"
        response = llm.create_chat_completion(
            messages=messages, stream=True, **self._sampling(options)
        )
        try:
            for chunk in response:
                if cancel is not None and cancel.is_set():
                    finish = "cancelled"
                    break
                choice = (chunk.get("choices") or [{}])[0]
                delta = (choice.get("delta") or {}).get("content") or ""
                reason = choice.get("finish_reason")
                if reason:
                    finish = self._finish_reason(reason)
                if not delta:
                    continue
                if first_token is None:
                    first_token = time.perf_counter()
                pieces.append(delta)
                yield StreamChunk(delta=delta, index=index)
                index += 1
        except Exception as exc:
            raise self._translate(exc, self._model_id, stage="generation") from exc
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()

        text = "".join(pieces)
        stats = self._stats(started, first_token, prompt, text, None, "tokenizer")
        yield StreamChunk(index=index, done=True, finish_reason=finish, stats=stats)


def build_backend() -> tuple[LlamaCppBackend, str | None]:
    """Create the llama.cpp backend and report why it is unavailable, if so."""
    backend = LlamaCppBackend()
    available, detail = backend.availability()
    return backend, None if available else detail
