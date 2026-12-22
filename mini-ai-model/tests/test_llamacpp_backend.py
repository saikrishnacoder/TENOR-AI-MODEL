"""llama.cpp backend unit tests: a fake runtime stands in for llama-cpp-python."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from mie.core.exceptions import (
    BackendOutOfMemoryError,
    InferenceCancelledError,
    InferenceError,
    ModelNotLoadedError,
)
from mie.inference import llamacpp
from mie.inference.llamacpp import LlamaCppBackend, build_backend
from mie.inference.types import GenerationOptions
from mie.models.schemas import ModelConfig


class FakeLlama:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.closed = False
        self.raise_on_generate: Exception | None = None

    def tokenize(self, data: bytes, add_bos: bool = False, special: bool = False) -> list[int]:
        return list(range(len(data.decode("utf-8").split())))

    def create_chat_completion(self, messages, stream=False, **kwargs):  # type: ignore[no-untyped-def]
        if self.raise_on_generate is not None:
            raise self.raise_on_generate
        if stream:
            return iter(
                [
                    {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": " there"}, "finish_reason": "stop"}]},
                ]
            )
        return {
            "choices": [{"message": {"content": "hi there"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    module = SimpleNamespace(
        Llama=FakeLlama,
        __version__="0.0-test",
        llama_supports_gpu_offload=lambda: True,
    )
    monkeypatch.setattr(llamacpp, "_llama_cpp", lambda: module)
    return module


def _weights(tmp_path: Path) -> Path:
    path = tmp_path / "weights.gguf"
    path.write_bytes(b"gguf")
    return path


def test_backend_exposes_the_full_interface(runtime: SimpleNamespace) -> None:
    backend, reason = build_backend()
    assert reason is None
    for name in ("load", "unload", "generate", "stream", "is_loaded", "loaded_model"):
        assert callable(getattr(backend, name, None)), name


def test_load_uses_device_and_requests(runtime: SimpleNamespace, tmp_path: Path) -> None:
    backend = LlamaCppBackend()
    config = ModelConfig(context_length=2048, threads=3, gpu_layers=20)

    loader = backend.load("tiny", _weights(tmp_path), config, device="cuda")

    assert loader == "llama.cpp:cuda"
    assert backend.is_loaded() and backend.loaded_model() == "tiny"
    llm = backend._llm
    assert llm.kwargs["n_gpu_layers"] == 20
    assert llm.kwargs["n_ctx"] == 2048
    assert llm.kwargs["n_threads"] == 3

    backend.unload()
    assert llm.closed and not backend.is_loaded()


def test_cpu_load_disables_gpu_layers(runtime: SimpleNamespace, tmp_path: Path) -> None:
    backend = LlamaCppBackend()
    backend.load("tiny", _weights(tmp_path), ModelConfig(gpu_layers=20), device="cpu")
    assert backend._llm.kwargs["n_gpu_layers"] == 0


def test_generate_records_runtime_usage(runtime: SimpleNamespace, tmp_path: Path) -> None:
    backend = LlamaCppBackend()
    backend.load("tiny", _weights(tmp_path), ModelConfig(), device="cpu")

    result = backend.generate("hello", GenerationOptions(max_tokens=8, temperature=0.2))

    assert result.text == "hi there"
    assert result.stats.usage_source == "llama.cpp"
    assert result.stats.prompt_tokens == 4
    assert result.stats.completion_tokens == 2
    assert result.stats.duration_ms >= 0


def test_stream_yields_tokens_then_final_stats(runtime: SimpleNamespace, tmp_path: Path) -> None:
    backend = LlamaCppBackend()
    backend.load("tiny", _weights(tmp_path), ModelConfig(), device="cpu")

    chunks = list(backend.stream("hello", GenerationOptions()))

    assert [chunk.delta for chunk in chunks[:-1]] == ["hi", " there"]
    assert chunks[-1].done and chunks[-1].finish_reason == "stop"
    assert chunks[-1].stats is not None
    assert chunks[-1].stats.completion_tokens == 2


def test_cancelled_stream_stops_and_reports(runtime: SimpleNamespace, tmp_path: Path) -> None:
    backend = LlamaCppBackend()
    backend.load("tiny", _weights(tmp_path), ModelConfig(), device="cpu")
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(InferenceCancelledError):
        list(backend.stream("hello", GenerationOptions(), cancel=cancel))


def test_runtime_oom_is_translated(runtime: SimpleNamespace, tmp_path: Path) -> None:
    backend = LlamaCppBackend()
    backend.load("tiny", _weights(tmp_path), ModelConfig(), device="cpu")
    backend._llm.raise_on_generate = RuntimeError("CUDA error: out of memory")

    with pytest.raises(BackendOutOfMemoryError):
        backend.generate("hello", GenerationOptions())


def test_other_runtime_failures_stay_typed(runtime: SimpleNamespace, tmp_path: Path) -> None:
    backend = LlamaCppBackend()
    backend.load("tiny", _weights(tmp_path), ModelConfig(), device="cpu")
    backend._llm.raise_on_generate = RuntimeError("model file is corrupt")

    with pytest.raises(InferenceError) as excinfo:
        backend.generate("hello", GenerationOptions())
    assert not isinstance(excinfo.value, BackendOutOfMemoryError)
    assert "generation" in excinfo.value.message


def test_generate_without_a_model_is_refused(runtime: SimpleNamespace) -> None:
    with pytest.raises(ModelNotLoadedError):
        LlamaCppBackend().generate("hello", GenerationOptions())
