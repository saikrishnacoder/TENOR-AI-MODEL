"""Cross-cutting infrastructure: settings, exceptions, logging, monitoring."""

from mie.core.exceptions import (
    AuthenticationError,
    BackendUnavailableError,
    ConfigurationError,
    ConfigurationFileError,
    HardwareDetectionError,
    InferenceError,
    LicenceNotAcceptedError,
    MieError,
    ModelIntegrityError,
    ModelNotFoundError,
    PathSecurityError,
    RequestTooLargeError,
    RuntimeStateError,
)
from mie.core.logging import configure_logging, get_logger
from mie.core.monitoring import ResourceSnapshot, snapshot_resources

__all__ = [
    "AuthenticationError",
    "BackendUnavailableError",
    "ConfigurationError",
    "ConfigurationFileError",
    "HardwareDetectionError",
    "InferenceError",
    "LicenceNotAcceptedError",
    "MieError",
    "ModelIntegrityError",
    "ModelNotFoundError",
    "PathSecurityError",
    "RequestTooLargeError",
    "ResourceSnapshot",
    "RuntimeStateError",
    "configure_logging",
    "get_logger",
    "snapshot_resources",
]
