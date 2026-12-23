"""Real-model integration tests: run only against an actually installed model.

These tests use the real llama.cpp runtime and real weights. They never download
anything: enable them with ``MIE_RUN_INTEGRATION=1`` once a model from the
approved catalog is installed through the model API
(``POST /api/v1/models/<model-id>/download``). Without the runtime or without
installed weights they skip with the reason, so the default test run stays fast
and offline.
"""

from __future__ import annotations

import pytest

from mie.inference.types import GenerationOptions

pytestmark = pytest.mark.integration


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
