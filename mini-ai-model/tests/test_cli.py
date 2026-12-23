"""CLI: version, doctor and models subcommands."""

from __future__ import annotations

import json

import pytest

from mie import __version__
from mie.cli import build_parser, main
from mie.config.settings import reset_settings_cache
from mie.inference.llamacpp import build_backend


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MIE_DATA_DIR", str(tmp_path / "cli-data"))
    reset_settings_cache()
    yield
    reset_settings_cache()


class TestParser:
    def test_requires_a_command(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args([])

    def test_serve_defaults(self) -> None:
        args = build_parser().parse_args(["serve"])
        assert args.command == "serve"
        assert args.reload is False


class TestCommands:
    def test_version(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["version"]) == 0
        assert __version__ in capsys.readouterr().out

    def test_doctor_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["doctor", "--json"]) == 0
        out = capsys.readouterr().out
        payload = json.loads(out[out.index("{") :])
        assert payload["version"] == __version__
        assert payload["hardware"]["ram_total_gb"] > 0
        backend, _ = build_backend()
        available, _detail = backend.availability()
        assert payload["runtime"]["backend"] == backend.name
        assert payload["runtime"]["backend_available"] is available
        assert payload["database"]

    def test_doctor_human_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["doctor"]) == 0
        out = capsys.readouterr().out
        assert "MIE" in out
        assert "CPU" in out
        assert "runtime" in out

    def test_models_list(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["models", "list"]) == 0
        out = capsys.readouterr().out
        assert "Catalog" in out
        assert "qwen2.5-1.5b-instruct-q4_k_m" in out
        assert "Local files" in out
