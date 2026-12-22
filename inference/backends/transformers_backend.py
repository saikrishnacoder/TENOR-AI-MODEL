"""Local Hugging Face Transformers backend (CPU or CUDA).

The model is loaded lazily on first use and kept in a module-level cache, so a
web worker never pays the load cost twice. Weights are read from a local cache
directory (``AI_HF_CACHE``) or the Hugging Face Hub.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Sequence

from ..base import ChatMessage, Generation, InferenceError, ModelInfo, Usage, coerce_messages

logger = logging.getLogger(__name__)

_CACHE: dict[tuple[str, str], tuple[object, object, str]] = {}
_LOCK = threading.Lock()


def _torch():
    try:
        import torch  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on install
        raise InferenceError(
            "PyTorch is not installed. Run: uv pip install -r requirements.txt"
        ) from exc
    return torch


class TransformersBackend:
    name = "transformers"

    def __init__(self, model_name: str, *, revision: str = "main", max_context: int = 4096, cache_dir: str | None = None) -> None:
        self.model_name = model_name
        self.revision = revision
        self.max_context = max_context
        self.cache_dir = cache_dir
        self._loaded_at: float | None = None

    # -- loading ------------------------------------------------------------
    def _load(self):
        torch = _torch()
        key = (self.model_name, self.revision)
        with _LOCK:
            if key in _CACHE:
                return _CACHE[key]
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except Exception as exc:  # pragma: no cover
                raise InferenceError("transformers is not installed") from exc

            cache_dir = Path(self.cache_dir) if self.cache_dir else None
            if cache_dir:
                cache_dir.mkdir(parents=True, exist_ok=True)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            logger.info("loading %s on %s", self.model_name, device)
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, revision=self.revision, cache_dir=str(cache_dir) if cache_dir else None
            )
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                revision=self.revision,
                torch_dtype=dtype,
                cache_dir=str(cache_dir) if cache_dir else None,
                low_cpu_mem_usage=True,
            )
            model.to(device)
            model.eval()
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            _CACHE[key] = (tokenizer, model, device)
            self._loaded_at = time.time()
            return _CACHE[key]

    # -- inference ----------------------------------------------------------
    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        stop: Sequence[str] | None = None,
    ) -> Generation:
        torch = _torch()
        tokenizer, model, device = self._load()
        chat = coerce_messages(messages)
        try:
            prompt = tokenizer.apply_chat_template(
                [m.as_dict() for m in chat], tokenize=False, add_generation_prompt=True
            )
        except Exception:  # model without a chat template
            prompt = "\n".join(f"{m.role}: {m.content}" for m in chat) + "\nassistant:"

        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_context - max_tokens)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        prompt_tokens = int(encoded["input_ids"].shape[-1])
        params = {
            "max_new_tokens": max_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "do_sample": temperature > 0,
            "repetition_penalty": 1.05,
        }
        if temperature > 0:
            params["temperature"] = max(0.01, temperature)
            params["top_p"] = 0.9
        with torch.no_grad():
            output = model.generate(**encoded, **params)
        new_tokens = output[0][prompt_tokens:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        for marker in stop or ():
            if marker in text:
                text = text.split(marker, 1)[0].strip()
        return Generation(
            text=text,
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=int(new_tokens.shape[-1])),
            model=self.model_name,
            backend=self.name,
        )

    def info(self) -> ModelInfo:
        _, model, device = self._load()
        config = getattr(model, "config", None)
        params = None
        try:
            params = sum(p.numel() for p in model.parameters())
        except Exception:  # pragma: no cover
            params = None
        return ModelInfo(
            name=self.model_name,
            backend=self.name,
            parameter_count=params,
            context_window=getattr(config, "max_position_embeddings", self.max_context),
            device=device,
        )


def local_model_path(model_name: str) -> str | None:
    """Return a local directory if the model was downloaded into the HF cache."""
    cache = os.environ.get("AI_HF_CACHE")
    if not cache:
        return None
    candidate = Path(cache) / f"models--{model_name.replace('/', '--')}"
    return str(candidate) if candidate.exists() else None
