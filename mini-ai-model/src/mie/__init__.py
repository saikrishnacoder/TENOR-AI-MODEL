"""Mini Intelligence Engine — a modular, locally executable AI engine."""

__version__ = "0.2.0"
APP_NAME = "Mini Intelligence Engine"

from mie.config.settings import Settings  # noqa: E402
from mie.core.exceptions import MieError  # noqa: E402
from mie.sdk import (  # noqa: E402
    DEFAULT_MODEL_ALIAS,
    EngineStatus,
    GenerateRequest,
    GenerateResponse,
    MIEEngine,
    ModelError,
    ModelInfo,
    SdkError,
    SdkLoadResult,
    StreamEvent,
)

__all__ = [
    "APP_NAME",
    "DEFAULT_MODEL_ALIAS",
    "EngineStatus",
    "GenerateRequest",
    "GenerateResponse",
    "MIEEngine",
    "MieError",
    "ModelError",
    "ModelInfo",
    "SdkError",
    "SdkLoadResult",
    "Settings",
    "StreamEvent",
    "__version__",
]
