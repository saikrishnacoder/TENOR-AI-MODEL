"""The public SDK facade: lifecycle, generation, streaming, status, cleanup."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mie import MIEEngine, ModelError, SdkError
from mie.config.settings import Settings
from mie.core.exceptions import InferenceError
from mie.inference.engine import InferenceEngine
from mie.models.catalog import Catalog, CatalogFile, CatalogModel
from mie.models.lifecycle import ModelState
from mie.models.manager import ModelManager
from tests.conftest import make_settings
from tests.fake_backend import FakeBackend


def _entry(
    model_id: str = "tiny", *, recommended: bool = True, **overrides: object
) -> CatalogModel:
    data: dict[str, object] = {
        "model_id": model_id,
        "display_name": "Tiny",
        "family": "test",
        "params_b": 0.1,
        "quantization": "Q4",
        "format": "gguf",
        "size_bytes": 64 * 1024**2,
        "sha256": None,
        "licence_spdx": "MIT",
        "licence_url": "https://example.invalid/l",
        "source_url": "https://example.invalid/s",
        "min_ram_gb": 1.0,
        "min_vram_mb": 0,
        "backend": "llamacpp",
        "context_length": 4096,
        "version": "1.0",
        "recommended": recommended,
        "files": [CatalogFile(name="weights.gguf", size_bytes=12)],
    }
    data.update(overrides)
    size = int(data["size_bytes"])
    data["files"] = [CatalogFile(name="weights.gguf", size_bytes=size)]
    return CatalogModel(**data)


def _hardware(vram_mb: int | None = None):
    devices = (
        [SimpleNamespace(name="GPU", vram_total_mb=vram_mb, driver_version="1", cuda_runtime="12")]
        if vram_mb
        else []
    )
    return SimpleNamespace(
        memory=SimpleNamespace(total_gb=16.0, available_gb=8.0),
        gpu=SimpleNamespace(available=vram_mb is not None, devices=devices),
    )


def _install(manager: ModelManager, model_id: str = "tiny") -> None:
    manager.lifecycle.transition(model_id, ModelState.DOWNLOADING, detail="test")
    manager.lifecycle.transition(model_id, ModelState.INSTALLED, detail="test")
    entry = manager._entry(model_id)
    directory = manager.model_dir / model_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "weights.gguf").open("wb") as handle:
        handle.truncate(int(entry.size_bytes))


def _engine(
    tmp_path: Path,
    *,
    catalog: Catalog | None = None,
    backend: FakeBackend | None = None,
    auto_load: bool = True,
) -> tuple[MIEEngine, ModelManager, FakeBackend]:
    settings: Settings = make_settings(tmp_path)
    backend = backend or FakeBackend()
    manager = ModelManager(
        settings,
        catalog=catalog or Catalog(models=[_entry(), _entry("other", recommended=False)]),
        hardware_provider=lambda: _hardware(),
    )
    inference = InferenceEngine(
        settings,
        manager,
        backend,
        hardware_provider=lambda: _hardware(),
    )
    manager.loader = inference
    engine = MIEEngine(
        settings=settings,
        manager=manager,
        inference=inference,
        auto_load=auto_load,
    )
    _install(manager)
    return engine, manager, backend


def test_load_default_resolves_recommended_model(tmp_path: Path) -> None:
    engine, manager, backend = _engine(tmp_path)

    result = engine.load_model("default")

    assert result.model_id == "tiny"
    assert result.state == "ready"
    assert result.device == "cpu"
    assert backend.loaded == "tiny"
    assert engine.status().loaded_model == "tiny"


def test_generate_returns_typed_response_and_records_stats(tmp_path: Path) -> None:
    engine, _, _ = _engine(tmp_path)
    engine.load_model()

    response = engine.generate("Explain artificial intelligence", max_tokens=64)

    assert response.text == "hello from the mock model"
    assert response.model_id == "tiny"
    assert response.finish_reason == "stop"
    assert response.stats.usage_source == "mock"
    assert engine.status().recent_generations == 1


def test_generate_auto_loads_and_can_be_disabled(tmp_path: Path) -> None:
    engine, _, _ = _engine(tmp_path)
    assert engine.generate("hi").model_id == "tiny"

    strict, _, _ = _engine(tmp_path / "strict", auto_load=False)
    with pytest.raises(ModelError, match="no model is loaded"):
        strict.generate("hi")


def test_stream_yields_deltas_then_terminal_event(tmp_path: Path) -> None:
    engine, _, _ = _engine(tmp_path)
    engine.load_model()

    events = list(engine.stream("hello there"))

    text = "".join(event.delta for event in events)
    assert text.strip() == "hello from the mock model"
    assert events[-1].done is True
    assert events[-1].finish_reason == "stop"
    assert events[-1].stats is not None
    assert all(isinstance(event.index, int) for event in events)


def test_stream_honours_unload_and_status(tmp_path: Path) -> None:
    engine, manager, _ = _engine(tmp_path)
    engine.load_model()

    engine.unload_model()

    assert manager.loaded_model is None
    assert engine.status().loaded_model is None


def test_model_errors_propagate_as_typed_exceptions(tmp_path: Path) -> None:
    backend = FakeBackend()
    engine, _, _ = _engine(tmp_path, backend=backend)
    engine.load_model()
    backend.fail_generate = InferenceError("boom")

    with pytest.raises(InferenceError):
        engine.generate("hi")


def test_unknown_model_raises_model_error(tmp_path: Path) -> None:
    engine, _, _ = _engine(tmp_path)
    from mie.core.exceptions import ModelNotFoundError

    with pytest.raises(ModelNotFoundError):
        engine.load_model("does-not-exist")


def test_empty_prompt_is_rejected_before_inference(tmp_path: Path) -> None:
    engine, _, backend = _engine(tmp_path)
    with pytest.raises(ValidationError):
        engine.generate("")
    assert backend.calls == []


def test_list_models_reports_state_and_metadata(tmp_path: Path) -> None:
    engine, _, _ = _engine(tmp_path)

    models = {info.model_id: info for info in engine.list_models()}

    assert set(models) == {"tiny", "other"}
    assert models["tiny"].recommended is True
    assert models["tiny"].installed is True
    assert models["tiny"].state == "installed"
    assert models["tiny"].licence_spdx == "MIT"
    assert models["other"].recommended is False


def test_configure_model_persists_settings(tmp_path: Path) -> None:
    engine, manager, _ = _engine(tmp_path)

    config = engine.configure_model("tiny", context_length=2048, threads=2)

    assert config.context_length == 2048
    assert manager.get_config("tiny").threads == 2


def test_close_unloads_and_blocks_further_use(tmp_path: Path) -> None:
    engine, manager, _ = _engine(tmp_path)
    engine.load_model()

    engine.close()

    assert manager.loaded_model is None
    with pytest.raises(SdkError, match="closed"):
        engine.generate("hi")
    engine.close()  # idempotent


def test_context_manager_cleans_up_on_exit(tmp_path: Path) -> None:
    engine, manager, _ = _engine(tmp_path)

    with engine as active:
        active.load_model()
        assert manager.loaded_model is not None

    assert manager.loaded_model is None
    with pytest.raises(SdkError):
        engine.status()


def test_status_reports_backend_and_model_dir(tmp_path: Path) -> None:
    engine, _, _ = _engine(tmp_path)

    status = engine.status()

    assert status.backend == "fake"
    assert status.backend_available is True
    assert status.supports_gpu_offload is True
    assert status.loaded_model is None
    assert str(engine.settings.model_directory) in status.model_dir


def test_missing_backend_raises_clear_error(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    with pytest.raises(ModelError, match="backend"):
        MIEEngine(settings=settings, backend=FakeBackend(available=False, reason="no llama.cpp"))
