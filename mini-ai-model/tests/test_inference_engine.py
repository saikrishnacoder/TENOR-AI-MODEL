"""Inference engine: memory-aware loading, single model, stats, cancellation."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from mie.config.settings import Settings
from mie.core.exceptions import (
    BackendOutOfMemoryError,
    InferenceError,
    InsufficientMemoryError,
    ModelBusyError,
    ModelNotLoadedError,
)
from mie.inference.engine import InferenceEngine
from mie.inference.types import GenerationOptions
from mie.models.catalog import Catalog, CatalogFile, CatalogModel
from mie.models.lifecycle import ModelState
from mie.models.manager import ModelManager
from tests.conftest import make_settings
from tests.fake_backend import FakeBackend


def _entry(**overrides: object) -> CatalogModel:
    data: dict[str, object] = {
        "model_id": "tiny",
        "display_name": "Tiny",
        "family": "test",
        "params_b": 0.1,
        "quantization": "Q4",
        "format": "gguf",
        "size_bytes": 512 * 1024**2,  # 0.5 GB of weights
        "sha256": None,
        "licence_spdx": "MIT",
        "licence_url": "https://example.invalid/l",
        "source_url": "https://example.invalid/s",
        "min_ram_gb": 1.0,
        "min_vram_mb": 0,
        "backend": "llamacpp",
        "context_length": 4096,
        "version": "1.0",
        "files": [CatalogFile(name="weights.gguf", size_bytes=12)],
    }
    data.update(overrides)
    size = int(data["size_bytes"])
    data["files"] = [CatalogFile(name="weights.gguf", size_bytes=size)]
    return CatalogModel(**data)


def _install(manager: ModelManager, model_id: str = "tiny") -> None:
    """Place a fake installation on disk and mark it installed."""
    manager.lifecycle.transition(model_id, ModelState.DOWNLOADING, detail="test")
    manager.lifecycle.transition(model_id, ModelState.INSTALLED, detail="test")
    entry = manager._entry(model_id)
    directory = manager.model_dir / model_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "weights.gguf").open("wb") as handle:
        handle.truncate(int(entry.size_bytes))


def _hardware(
    total_gb: float = 16.0, available_gb: float | None = None, vram_mb: int | None = None
):
    devices = (
        [SimpleNamespace(name="GPU", vram_total_mb=vram_mb, driver_version="1", cuda_runtime="12")]
        if vram_mb
        else []
    )
    return SimpleNamespace(
        memory=SimpleNamespace(
            total_gb=total_gb,
            available_gb=available_gb if available_gb is not None else total_gb / 2,
        ),
        gpu=SimpleNamespace(available=vram_mb is not None, devices=devices),
    )


def _engine(
    tmp_path: Path,
    catalog: Catalog,
    backend: FakeBackend | None = None,
    *,
    vram_mb: int | None = None,
    total_gb: float = 16.0,
) -> tuple[InferenceEngine, ModelManager, FakeBackend]:
    settings: Settings = make_settings(tmp_path)
    backend = backend or FakeBackend()
    manager = ModelManager(
        settings,
        catalog=catalog,
        hardware_provider=lambda: _hardware(total_gb=total_gb, vram_mb=vram_mb),
    )
    engine = InferenceEngine(
        settings,
        manager,
        backend,
        hardware_provider=lambda: _hardware(total_gb=total_gb, vram_mb=vram_mb),
    )
    manager.loader = engine
    return engine, manager, backend


def test_load_and_generate_record_stats(tmp_path: Path) -> None:
    engine, manager, backend = _engine(tmp_path, Catalog(models=[_entry()]))
    _install(manager)

    response = manager.load("tiny")

    assert response.state == "ready"
    assert response.weights_in_memory is True
    assert response.loader == "fake:cpu"
    assert backend.loaded == "tiny"

    result = engine.generate("hello world", GenerationOptions(max_tokens=32))

    assert result.text == backend.text
    assert result.stats.prompt_tokens == 2
    assert result.stats.usage_source == "mock"
    status = engine.status()
    assert status.loaded_model == "tiny"
    assert status.last_generation == result.stats
    assert status.recent_generations == 1


def test_generate_requires_a_loaded_model(tmp_path: Path) -> None:
    engine, _manager, _backend = _engine(tmp_path, Catalog(models=[_entry()]))
    with pytest.raises(ModelNotLoadedError):
        engine.generate("hello", GenerationOptions())


def test_model_mismatch_is_rejected(tmp_path: Path) -> None:
    engine, manager, backend = _engine(tmp_path, Catalog(models=[_entry()]))
    _install(manager)
    manager.load("tiny")

    with pytest.raises(ModelBusyError):
        engine.generate("hi", GenerationOptions(), model_id="other")


def test_single_model_guard(tmp_path: Path) -> None:
    entry_a = _entry(model_id="a")
    entry_b = _entry(model_id="b")
    engine, manager, backend = _engine(tmp_path, Catalog(models=[entry_a, entry_b]))
    for model_id in ("a", "b"):
        _install(manager, model_id)
    manager.load("a")

    with pytest.raises(ModelBusyError):
        manager.load("b")
    assert backend.loaded == "a"

    manager.unload("a")
    manager.load("b")
    assert backend.loaded == "b"


def test_memory_refusal_for_large_models(tmp_path: Path) -> None:
    entry = _entry(size_bytes=40 * 1024**3, min_ram_gb=40.0)
    engine, manager, _backend = _engine(
        tmp_path, Catalog(models=[entry]), total_gb=16.0, vram_mb=8192
    )
    with pytest.raises(InsufficientMemoryError):
        engine.load("tiny", manager.model_dir, engine.manager.get_config("tiny"))


def test_vram_refusal_when_gpu_is_too_small(tmp_path: Path) -> None:
    entry = _entry(min_vram_mb=8192)
    engine, manager, _backend = _engine(tmp_path, Catalog(models=[entry]), vram_mb=4096)
    config = engine.manager.get_config("tiny").model_copy(update={"device": "cuda"})

    with pytest.raises(InsufficientMemoryError):
        engine.load("tiny", manager.model_dir, config)


def test_device_choice_prefers_compatible_gpu(tmp_path: Path) -> None:
    small = _entry(model_id="small", size_bytes=1024**3)
    big = _entry(model_id="big", size_bytes=8 * 1024**3)
    engine, manager, backend = _engine(
        tmp_path, Catalog(models=[small, big]), vram_mb=8192, total_gb=16.0
    )

    assert engine.choose_device(small) == "cuda"
    assert engine.choose_device(big) == "cpu"

    loader = engine.load("small", manager.model_dir, engine.manager.get_config("small"))
    assert loader == "fake:cuda"
    assert backend.device == "cuda"


def test_oom_during_load_is_reported(tmp_path: Path) -> None:
    entry = _entry()
    backend = FakeBackend()
    backend.fail_load = MemoryError("CUDA out of memory: failed to allocate 3.2 GiB")
    engine, manager, _ = _engine(tmp_path, Catalog(models=[entry]), backend, vram_mb=8192)

    with pytest.raises(BackendOutOfMemoryError) as excinfo:
        engine.load("tiny", manager.model_dir, engine.manager.get_config("tiny"))
    assert excinfo.value.code == "model_out_of_memory"


def test_oom_from_the_runtime_is_translated(tmp_path: Path) -> None:
    entry = _entry()
    backend = FakeBackend()
    backend.fail_generate = MemoryError("llm推理失败: not enough memory")
    engine, manager, _ = _engine(tmp_path, Catalog(models=[entry]), backend)
    _install(manager)
    manager.load("tiny")

    with pytest.raises(BackendOutOfMemoryError):
        engine.generate("hi", GenerationOptions())


def test_inference_failure_is_typed_not_substituted(tmp_path: Path) -> None:
    entry = _entry()
    backend = FakeBackend()
    backend.fail_generate = RuntimeError("segfault in the backend")
    engine, manager, _ = _engine(tmp_path, Catalog(models=[entry]), backend)
    _install(manager)
    manager.load("tiny")

    with pytest.raises(InferenceError) as excinfo:
        engine.generate("hi", GenerationOptions())
    assert excinfo.value.code == "inference_error"
    assert "segfault" in excinfo.value.message


def test_streaming_records_final_stats(tmp_path: Path) -> None:
    entry = _entry()
    engine, manager, backend = _engine(tmp_path, Catalog(models=[entry]))
    _install(manager)
    manager.load("tiny")

    chunks = list(engine.stream("hello", GenerationOptions()))

    assert "".join(chunk.delta for chunk in chunks).strip() == backend.text
    final = chunks[-1]
    assert final.done is True
    assert final.finish_reason == "stop"
    assert final.stats is not None and final.stats.completion_tokens == len(backend.text.split(" "))
    assert engine.status().recent_generations == 1


def test_streaming_cancellation(tmp_path: Path) -> None:
    entry = _entry()
    engine, manager, _ = _engine(tmp_path, Catalog(models=[entry]))
    _install(manager)
    manager.load("tiny")
    cancel = threading.Event()
    cancel.set()

    chunks = list(engine.stream("hello", GenerationOptions(), cancel=cancel))

    assert chunks[-1].finish_reason == "cancelled"
    assert engine.status().recent_generations == 0


def test_stats_history_is_bounded(tmp_path: Path) -> None:
    entry = _entry()
    engine, manager, _ = _engine(tmp_path, Catalog(models=[entry]))
    _install(manager)
    manager.load("tiny")

    for _ in range(15):
        engine.generate("hi", GenerationOptions())

    assert engine.status().recent_generations == 10


def test_unload_releases_the_runtime(tmp_path: Path) -> None:
    entry = _entry()
    engine, manager, backend = _engine(tmp_path, Catalog(models=[entry]))
    _install(manager)
    manager.load("tiny")

    manager.unload("tiny")

    assert backend.loaded is None
    assert engine.status().loaded_model is None
    with pytest.raises(ModelNotLoadedError):
        engine.generate("hi", GenerationOptions())


def test_options_flow_through_to_the_backend(tmp_path: Path) -> None:
    entry = _entry()
    engine, manager, backend = _engine(tmp_path, Catalog(models=[entry]))
    _install(manager)
    manager.load("tiny")

    options = GenerationOptions(
        max_tokens=77, temperature=0.15, top_p=0.5, repetition_penalty=1.3, seed=9
    )
    engine.generate("hi", options)

    _kind, _prompt, sent = backend.calls[0]
    assert sent == options
