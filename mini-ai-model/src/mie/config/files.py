"""Configuration file support (TOML).

Precedence, highest first: explicit arguments, ``MIE_*`` environment variables,
``.env``, the configuration file, defaults. The file path comes from
``--config``/``MIE_CONFIG_FILE`` or ``./mie.toml`` when that file exists.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from pydantic_settings import PydanticBaseSettingsSource

from mie.core.exceptions import ConfigurationFileError

CONFIG_PATH_ENV = "MIE_CONFIG_FILE"
DEFAULT_CONFIG_NAME = "mie.toml"
CONFIG_SECTION = "mie"


def resolve_config_file(explicit: Path | None = None) -> Path | None:
    """Return the configuration file to read, or ``None`` when there is none."""
    if explicit is not None:
        return Path(explicit).expanduser()
    from_env = os.environ.get(CONFIG_PATH_ENV)
    if from_env:
        return Path(from_env).expanduser()
    default = Path.cwd() / DEFAULT_CONFIG_NAME
    return default if default.is_file() else None


def load_config_file(path: Path) -> dict[str, Any]:
    """Read a TOML configuration file and return its flat settings mapping."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationFileError(
            f"Cannot read configuration file: {path}", path=str(path)
        ) from exc

    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigurationFileError(
            f"Invalid TOML in configuration file {path}: {exc}", path=str(path)
        ) from exc

    section: Any = data.get(CONFIG_SECTION, data)
    if not isinstance(section, dict):
        raise ConfigurationFileError(
            f"Configuration section [{CONFIG_SECTION}] must be a table", path=str(path)
        )
    return dict(section)


class TomlConfigSettingsSource(PydanticBaseSettingsSource):
    """pydantic-settings source that reads a TOML file (lowest precedence)."""

    def __init__(self, settings_cls: type, path: Path | None) -> None:
        super().__init__(settings_cls)
        self.path = path
        self._data: dict[str, Any] = load_config_file(path) if path is not None else {}

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return self._data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(self._data)
