"""Structured logging built on the standard library.

Console output by default; single-line JSON when ``log_json`` (or a request for
a machine-readable stream) is enabled. Optional configuration comes from the
packaged ``resources/logging.json`` or an explicit ``MIE_LOG_CONFIG_FILE``.
"""

from __future__ import annotations

import json
import logging
import logging.config
from pathlib import Path
from typing import Any

DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

PACKAGE_LOGGING_CONFIG = Path(__file__).resolve().parents[1] / "resources" / "logging.json"

_RESERVED_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


class JsonFormatter(logging.Formatter):
    """Render each record as one JSON object, including structured extras."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, DATE_FORMAT),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in _RESERVED_ATTRS or key.startswith("_"):
                continue
            if isinstance(value, (str, int, float, bool, type(None))):
                payload[key] = value
            else:
                payload[key] = str(value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def _load_file_config(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        # Logging configuration must never stop the application from starting.
        return None


def configure_logging(
    level: str = "INFO",
    *,
    json_output: bool = False,
    config_file: Path | None = None,
    force: bool = False,
) -> None:
    """Apply logging configuration (idempotent unless ``force`` is set)."""
    root = logging.getLogger()
    if root.handlers and not force:
        root.setLevel(level.upper())
        return

    if force:
        for handler in list(root.handlers):
            root.removeHandler(handler)

    config = _load_file_config(config_file)
    if config is not None:
        logging.config.dictConfig(config)
    else:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(DEFAULT_FORMAT, DATE_FORMAT))
        root.addHandler(handler)

    root.setLevel(level.upper())
    if json_output:
        for handler in root.handlers:
            handler.setFormatter(JsonFormatter())

    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def _load_file_config(config_file: Path | None) -> dict[str, Any] | None:
    path = Path(config_file) if config_file is not None else PACKAGE_LOGGING_CONFIG
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        # Logging configuration must never stop the application from starting.
        return None


def get_logger(name: str | None = None) -> logging.Logger:
    """Return the MIE logger (or a child of it)."""
    return logging.getLogger("mie" if not name else f"mie.{name}")
