"""The quickstart example script runs against a stand-in engine."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from mie.inference.types import TokenStats

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "sdk_quickstart.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("sdk_quickstart", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeStreamEngine:
    def __init__(self, events):
        self._events = events
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def load_model(self, model_id):
        return SimpleNamespace(model_id="tiny", device="cpu", state="ready")

    def stream(self, prompt, *, max_tokens):
        yield from self._events

    def generate(self, prompt, *, max_tokens):
        return SimpleNamespace(
            text="mocked answer",
            model_id="tiny",
            finish_reason="stop",
            device="cpu",
            stats=TokenStats(
                prompt_tokens=3,
                completion_tokens=2,
                duration_ms=12.0,
                tokens_per_second=166.6,
                usage_source="mock",
            ),
        )

    def status(self):
        return SimpleNamespace(backend="fake", model_dir="C:/models")


def _stats() -> TokenStats:
    return TokenStats(
        prompt_tokens=3,
        completion_tokens=2,
        duration_ms=12.0,
        tokens_per_second=166.6,
        usage_source="mock",
    )


def test_example_runs_in_generate_mode(monkeypatch, capsys) -> None:
    module = _load_example()
    engine = _FakeStreamEngine([])
    monkeypatch.setattr(module, "MIEEngine", lambda: engine)

    assert module.main(["--max-tokens", "8"]) == 0
    out = capsys.readouterr().out
    assert "mocked answer" in out
    assert "timed" not in out
    assert engine.closed is True


def test_example_streams_tokens(monkeypatch, capsys) -> None:
    module = _load_example()
    events = [
        SimpleNamespace(delta="Hello ", done=False, finish_reason=None, stats=None),
        SimpleNamespace(
            delta="world",
            done=False,
            finish_reason=None,
            stats=None,
        ),
        SimpleNamespace(
            delta="",
            done=True,
            finish_reason="stop",
            stats=_stats(),
        ),
    ]
    monkeypatch.setattr(module, "MIEEngine", lambda: _FakeStreamEngine(events))

    assert module.main(["--stream"]) == 0
    out = capsys.readouterr().out
    assert "Hello world" in out


def test_example_stream_without_tokens_fails(monkeypatch) -> None:
    module = _load_example()
    events = [SimpleNamespace(delta="", done=True, finish_reason="cancelled", stats=None)]
    monkeypatch.setattr(module, "MIEEngine", lambda: _FakeStreamEngine(events))

    assert module.main(["--stream"]) == 1


def test_example_reports_mie_errors(monkeypatch, capsys) -> None:
    module = _load_example()

    class _Broken:
        def __enter__(self):
            raise module.MieError("no backend")

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(module, "MIEEngine", lambda: _Broken())

    assert module.main([]) == 1
    assert "MIE error: no backend" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--help"])
def test_example_help_exits_cleanly(monkeypatch, capsys, flag) -> None:
    module = _load_example()
    with pytest.raises(SystemExit) as excinfo:
        module.main([flag])
    assert excinfo.value.code == 0
