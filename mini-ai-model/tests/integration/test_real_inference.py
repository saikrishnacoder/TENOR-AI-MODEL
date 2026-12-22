"""Real-model integration tests: run only against an actually installed model.

These tests use the real llama.cpp runtime and real weights. They never download
anything: enable them with ``MIE_RUN_INTEGRATION=1`` once a model from the
approved catalog is installed through the model API
(``POST /api/v1/models/<model-id>/download``). Without the runtime or without
installed weights they skip with the reason, so the default test run stays fast
and offline.
"""

from __future__ import annotations

import os

import pytest

from mie.config.settings import Settings
from mie.inference.engine import InferenceEngine
from mie.inference.llamacpp import build_backend
from mie.inference.types import GenerationOptions
from mie.models.lifecycle import ModelState
from mie.models.manager import ModelManager

pytestmark = pytest.mark.integration


def _engine() -> tuple[InferenceEngine, ModelManager, str]:
    if os.environ.get("MIE_RUN_INTEGRATION") != "1":
        pytest.skip("set MIE_RUN_INTEGRATION=1 to run real-model integration tests")

    backend, reason = build_backend()
    if reason is not None:
        pytest.skip(f"llama.cpp runtime unavailable: {reason}")

    settings = Settings()
    manager = ModelManager(settings)
    engine = InferenceEngine(settings, manager, backend)
    manager.loader = engine

    installed = [
        model for model in manager.list_models().models if model.state == ModelState.INSTALLED
    ]
    if not installed:
        pytest.skip(
            f"no installed model under {settings.model_directory}; download one "
            "through POST /api/v1/models/{model_id}/download first"
        )
    return engine, manager, installed[0].model_id


@pytest.fixture(scope="module")
def loaded() -> tuple[InferenceEngine, ModelManager, str]:
    engine, manager, model_id = _engine()
    manager.load(model_id)
    yield engine, manager, model_id
    manager.unload(model_id)


def test_real_completion_returns_model_text_and_stats(loaded) -> None:
    engine, _manager, model_id = loaded
    result = engine.generate(
        "Reply with one short sentence: what is the capital of France?",
        GenerationOptions(max_tokens=32, temperature=0.0),
    )
    assert result.text.strip(), "the model returned no text"
    assert result.stats.completion_tokens > 0
    assert result.stats.duration_ms > 0
    assert engine.status().loaded_model == model_id


def test_real_stream_yields_incremental_text(loaded) -> None:
    engine, _manager, _model_id = loaded
    pieces = []
    final = None
    for chunk in engine.stream("Count from one to five.", GenerationOptions(max_tokens=32)):
        if chunk.delta:
            pieces.append(chunk.delta)
        if chunk.done:
            final = chunk
    text = "".join(pieces).strip()
    assert text, "the stream produced no text"
    assert final is not None and final.stats is not None
