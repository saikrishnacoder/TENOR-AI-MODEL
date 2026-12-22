"""Configuration: defaults, environment variables, TOML file and precedence."""

from __future__ import annotations

from pathlib import Path

import pytest

from mie.config.settings import Settings, default_data_dir, get_settings, reset_settings_cache
from mie.core.exceptions import ConfigurationFileError
from tests.conftest import make_settings


class TestDefaults:
    def test_core_defaults(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        settings = Settings()
        assert settings.app_name == "Mini Intelligence Engine"
        assert settings.app_version.startswith("0.2.")
        assert settings.environment == "development"
        assert settings.host == "127.0.0.1"
        assert settings.port == 8000
        assert settings.log_level == "INFO"
        assert settings.require_token is False
        assert settings.database_path.name == "mie.db"
        assert settings.model_directory.name == "models"
        assert settings.allowed_hosts == ["127.0.0.1", "localhost", "::1"]

    def test_default_data_dir_is_per_user(self) -> None:
        resolved = default_data_dir()
        assert resolved.is_absolute()
        assert resolved.name.lower() == "mie"

    def test_ensure_directories(self, tmp_path: Path) -> None:
        settings = make_settings(tmp_path)
        assert not settings.data_dir.exists()
        settings.ensure_directories()
        assert settings.data_dir.is_dir()
        assert settings.model_directory.is_dir()
        assert settings.token_path.parent == settings.data_dir

    def test_get_settings_is_cached(self) -> None:
        reset_settings_cache()
        assert get_settings() is get_settings()
        reset_settings_cache()


class TestEnvironment:
    def test_env_variables_are_read(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("MIE_PORT", "9010")
        monkeypatch.setenv("MIE_LOG_LEVEL", "debug")
        monkeypatch.setenv("MIE_DATA_DIR", str(tmp_path / "envdata"))
        monkeypatch.setenv("MIE_REQUIRE_TOKEN", "1")
        settings = Settings()
        assert settings.port == 9010
        assert settings.log_level == "DEBUG"
        assert settings.data_dir == tmp_path / "envdata"
        assert settings.require_token is True

    def test_invalid_log_level_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("MIE_LOG_LEVEL", "loud")
        with pytest.raises(ValueError, match="log_level"):
            Settings()

    def test_invalid_port_rejected(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("MIE_PORT", "70000")
        with pytest.raises(ValueError):
            Settings()

    def test_empty_allowed_hosts_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("MIE_ALLOWED_HOSTS", '["  "]')
        with pytest.raises(ValueError, match="allowed_hosts"):
            Settings()


class TestConfigurationFile:
    def _write(self, tmp_path: Path, body: str) -> Path:
        path = tmp_path / "mie.toml"
        path.write_text(body, encoding="utf-8")
        return path

    def test_toml_file_is_read(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        self._write(
            tmp_path,
            '[mie]\nport = 8123\nenvironment = "staging"\ndata_dir = "custom-data"\n',
        )
        settings = Settings()
        assert settings.port == 8123
        assert settings.environment == "staging"
        assert settings.data_dir == Path("custom-data")

    def test_environment_beats_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        self._write(tmp_path, "[mie]\nport = 8123\n")
        monkeypatch.setenv("MIE_PORT", "8999")
        assert Settings().port == 8999

    def test_explicit_argument_beats_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("MIE_PORT", "8999")
        assert Settings(port=7777).port == 7777

    def test_explicit_config_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        custom = tmp_path / "elsewhere.toml"
        custom.write_text("[mie]\nport = 8181\n", encoding="utf-8")
        monkeypatch.setenv("MIE_CONFIG_FILE", str(custom))
        assert Settings().port == 8181

    def test_missing_config_file_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("MIE_CONFIG_FILE", str(tmp_path / "absent.toml"))
        with pytest.raises(ConfigurationFileError):
            Settings()

    def test_invalid_toml_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        self._write(tmp_path, "port = [unterminated\n")
        with pytest.raises(ConfigurationFileError, match="Invalid TOML"):
            Settings()
