"""The MIE Core public SDK: one stable Python interface over every capability.

``MIEEngine`` is the single entry point for embedding MIE in any Python
program, independently of the REST API and the Studio frontend::

    from mie import MIEEngine

    engine = MIEEngine()
    engine.load_model("default")
    response = engine.generate("Explain artificial intelligence")
    print(response.text)

The facade owns nothing itself: it composes the model manager and the
inference engine, translates their typed errors into SDK errors and wraps
every result in its own pydantic models so callers never touch internal
types unless they want to.

Interface change versus the original sketch: ``generate`` accepts optional
keyword arguments (``system_prompt``, sampling controls, ``auto_load``) and
returns a :class:`GenerateResponse` object rather than a bare string; the
text is on ``response.text``. ``load_model("default")`` resolves ``default``
to the catalog's recommended model.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any, Literal

from pydantic import BaseModel, Field

from mie.config.settings import Settings
from mie.core.exceptions import MieError, ModelNotFoundError
from mie.inference.engine import InferenceEngine
from mie.inference.llamacpp import build_backend
from mie.inference.types import GenerationOptions, TokenStats
from mie.models.manager import ModelManager
from mie.models.schemas import ModelConfig

DEFAULT_MODEL_ALIAS = "default"

__all__ = [
    "DEFAULT_MODEL_ALIAS",
    "EngineStatus",
    "GenerateRequest",
    "GenerateResponse",
    "MIEEngine",
    "ModelInfo",
    "ModelError",
    "SdkLoadResult",
    "SdkError",
    "StreamEvent",
]


class SdkError(MieError):
    """Base class for every error raised through the SDK."""


class ModelError(SdkError):
    """A model-level failure: unknown id, not loaded, busy or backend error."""


class GenerateRequest(BaseModel):
    """Typed request for one generation."""

    prompt: str = Field(min_length=1, max_length=100_000)
    system_prompt: str | None = Field(default=None, max_length=10_000)
    model_id: str | None = None
    max_tokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    stop: list[str] = Field(default_factory=list, max_length=8)
    seed: int = Field(default=-1, ge=-1)


class GenerateResponse(BaseModel):
    """Typed response for one completed generation."""

    text: str
    model_id: str
    finish_reason: Literal["stop", "length", "cancelled"]
    device: Literal["cpu", "cuda"]
    stats: TokenStats


class StreamEvent(BaseModel):
    """One incremental piece of a streaming generation."""

    delta: str = ""
    index: int = Field(default=0, ge=0)
    done: bool = False
    finish_reason: Literal["stop", "length", "cancelled"] | None = None
    stats: TokenStats | None = None


class ModelInfo(BaseModel):
    """Summary of one catalog model and its local state."""

    model_id: str
    name: str
    version: str
    state: str
    installed: bool
    recommended: bool
    licence_spdx: str | None = None
    source_url: str | None = None
    size_bytes: int | None = None


class SdkLoadResult(BaseModel):
    """Result of an explicit or implicit model load."""

    model_id: str
    state: str
    device: Literal["cpu", "cuda"]
    loader: str
    path: str
    load_time_ms: float = Field(ge=0)


class EngineStatus(BaseModel):
    """Runtime status: backend, loaded model and recent generation counts."""

    backend: str
    backend_available: bool
    backend_reason: str | None = None
    supports_gpu_offload: bool
    loaded_model: str | None
    device: Literal["cpu", "cuda"] | None
    model_dir: str
    recent_generations: int
    last_generation: TokenStats | None


class MIEEngine:
    """Public SDK facade over model management and local inference."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        manager: ModelManager | None = None,
        inference: InferenceEngine | None = None,
        backend: Any | None = None,
        auto_load: bool = True,
    ) -> None:
        """Compose the engine. All parts are injectable for tests."""
        self.settings = settings or Settings()
        self.manager = manager or ModelManager(self.settings)
        if inference is None:
            backend_obj, reason = (backend, None) if backend is not None else build_backend()
            if backend_obj is None or not backend_obj.availability()[0]:
                detail = reason or (backend_obj.availability()[1] if backend_obj else "no backend")
                raise ModelError(
                    f"the inference backend is not available on this machine: {detail}"
                )
            inference = InferenceEngine(self.settings, self.manager, backend_obj)
        self.inference = inference
        self.auto_load = auto_load
        self._closed = False

    # ---- model lifecycle -------------------------------------------------
    def _resolve_model_id(self, model_id: str | None) -> str:
        if model_id in (None, DEFAULT_MODEL_ALIAS):
            recommended = self.manager.catalog.recommended()
            if not recommended:
                raise ModelNotFoundError("the catalog has no recommended model")
            return recommended[0].model_id
        return model_id

    def load_model(self, model_id: str | None = DEFAULT_MODEL_ALIAS) -> SdkLoadResult:
        """Load a model (``default`` selects the catalog's recommended one)."""
        self._ensure_open()
        resolved = self._resolve_model_id(model_id)
        response = self.manager.load(resolved)
        return SdkLoadResult(
            model_id=response.model_id,
            state=response.state,
            device=response.loader.endswith(":cuda") and "cuda" or "cpu",
            loader=response.loader,
            path=response.path,
            load_time_ms=0.0,
        )

    def unload_model(self, model_id: str | None = None) -> None:
        """Unload the current model; ``model_id`` must match it when given."""
        self._ensure_open()
        loaded = self.manager.loaded_model
        if loaded is None:
            return
        if model_id is not None and model_id != loaded.model_id:
            raise ModelError(
                f"{model_id!r} is not the loaded model",
                model_id=model_id,
            )
        self.manager.unload(loaded.model_id)

    def list_models(self) -> list[ModelInfo]:
        """Every catalog model with its local installation state."""
        self._ensure_open()
        infos: list[ModelInfo] = []
        for summary in self.manager.list_models().models:
            installed = summary.state not in ("not_installed", "downloading")
            infos.append(
                ModelInfo(
                    model_id=summary.model_id,
                    name=summary.display_name,
                    version=summary.version,
                    state=summary.state,
                    installed=installed,
                    recommended=summary.recommended,
                    licence_spdx=getattr(summary, "licence_spdx", None),
                    source_url=getattr(summary, "source_url", None),
                    size_bytes=getattr(summary, "size_bytes", None),
                )
            )
        return infos

    def configure_model(self, model_id: str | None = None, **config: Any) -> ModelConfig:
        """Persist per-model runtime configuration (context, device, ...)."""
        self._ensure_open()
        resolved = self._resolve_model_id(model_id)
        return self.manager.set_config(resolved, ModelConfig(**config))

    # ---- generation ------------------------------------------------------
    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        model_id: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        stop: list[str] | None = None,
        seed: int = -1,
        cancel_token: threading.Event | None = None,
    ) -> GenerateResponse:
        """Generate one completion from a prompt (auto-loads when enabled)."""
        request = GenerateRequest(
            prompt=prompt,
            system_prompt=system_prompt,
            model_id=model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop=stop or [],
            seed=seed,
        )
        return self._generate(request, cancel_token=cancel_token)

    def _generate(
        self,
        request: GenerateRequest,
        *,
        cancel_token: threading.Event | None = None,
    ) -> GenerateResponse:
        self._ensure_open()
        resolved = self._resolve_model_id(request.model_id)
        self._ensure_ready(resolved)
        options = GenerationOptions(
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            stop=request.stop,
            seed=request.seed,
        )
        try:
            result = self.inference.generate(
                request.prompt,
                options,
                system_prompt=request.system_prompt,
                model_id=resolved,
                cancel=cancel_token,
            )
        except MieError:
            raise
        except Exception as exc:
            raise ModelError(f"generation failed: {exc}", model_id=resolved) from exc
        return GenerateResponse(
            text=result.text,
            model_id=result.model_id,
            finish_reason=result.finish_reason,
            device=result.device,
            stats=result.stats,
        )

    def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        model_id: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        stop: list[str] | None = None,
        seed: int = -1,
        cancel_token: threading.Event | None = None,
    ) -> Iterator[StreamEvent]:
        """Stream one completion as incremental :class:`StreamEvent` pieces."""
        self._ensure_open()
        resolved = self._resolve_model_id(model_id)
        self._ensure_ready(resolved)
        options = GenerationOptions(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop=stop or [],
            seed=seed,
        )
        for chunk in self.inference.stream(
            prompt,
            options,
            system_prompt=system_prompt,
            model_id=resolved,
            cancel=cancel_token,
        ):
            yield StreamEvent(
                delta=chunk.delta,
                index=chunk.index,
                done=chunk.done,
                finish_reason=chunk.finish_reason,
                stats=chunk.stats,
            )

    # ---- status and configuration ---------------------------------------
    def status(self) -> EngineStatus:
        """Current runtime status: backend, loaded model, statistics."""
        self._ensure_open()
        raw = self.inference.status()
        return EngineStatus(
            backend=raw.backend,
            backend_available=raw.backend_available,
            backend_reason=raw.backend_reason,
            supports_gpu_offload=raw.supports_gpu_offload,
            loaded_model=raw.loaded_model,
            device=raw.device,
            model_dir=raw.model_dir,
            recent_generations=raw.recent_generations,
            last_generation=raw.last_generation,
        )

    @property
    def settings(self) -> Settings:  # type: ignore[override]
        return self._settings

    @settings.setter
    def settings(self, value: Settings) -> None:
        self._settings = value

    # ---- context management and cleanup ---------------------------------
    def _ensure_open(self) -> None:
        if self._closed:
            raise SdkError("the engine has been closed; create a new MIEEngine")

    def _ensure_ready(self, model_id: str) -> None:
        loaded = self.manager.loaded_model
        if loaded is not None and loaded.model_id == model_id:
            return
        if not self.auto_load:
            raise ModelError(
                f"no model is loaded; call load_model({model_id!r}) first",
                model_id=model_id,
            )
        self.load_model(model_id)

    def close(self) -> None:
        """Release the loaded model and mark the engine unusable."""
        if self._closed:
            return
        try:
            loaded = self.manager.loaded_model
            if loaded is not None:
                self.manager.unload(loaded.model_id)
        finally:
            self._closed = True

    def __enter__(self) -> MIEEngine:
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
