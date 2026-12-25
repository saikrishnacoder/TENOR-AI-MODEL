"""Typed application configuration.

Settings come from, highest priority first: explicit ``Settings(...)``
arguments, ``MIE_*`` environment variables, a ``.env`` file in the working
directory, a TOML configuration file (``mie.toml`` or ``MIE_CONFIG_FILE``), and
finally the defaults below.
"""

from __future__ import annotations

import ipaddress
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from mie import APP_NAME, __version__
from mie.config.files import TomlConfigSettingsSource, resolve_config_file

Environment = Literal["development", "staging", "production", "test"]
ContextStrategy = Literal["drop_oldest", "summarise", "error"]
EmbeddingBackend = Literal["auto", "hashing", "llama_cpp"]

LOG_LEVELS = ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG")
ENVIRONMENTS: tuple[str, ...] = ("development", "staging", "production", "test")


def is_loopback_host(host: str) -> bool:
    """True for loopback bind addresses (``localhost``, ``::1``, ``127.0.0.0/8``)."""
    candidate = host.strip().lower()
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    if candidate == "localhost":
        return True
    try:
        return ipaddress.ip_address(candidate).is_loopback
    except ValueError:
        return False


def default_data_dir() -> Path:
    """Per-user data directory: ``%LOCALAPPDATA%\\MIE`` on Windows."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "MIE"
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "mie"
    return Path.home() / ".local" / "share" / "mie"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MIE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = APP_NAME
    app_version: str = __version__
    environment: Environment = "development"

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    allow_non_local_bind: bool = False

    log_level: str = "INFO"
    log_json: bool = False
    log_config_file: Path | None = None

    data_dir: Path = Field(default_factory=default_data_dir)
    database_filename: str = "mie.db"
    model_subdir: str = "models"
    model_dir: Path | None = None
    storage_quota_gb: float | None = Field(default=None, gt=0)

    # Conversation context: its own SQLite file, budgets and overflow policy.
    session_database_filename: str = "sessions.db"
    session_db_path: Path | None = None
    session_context_tokens: int = Field(default=4096, ge=128, le=1_048_576)
    session_reserved_output_tokens: int = Field(default=512, ge=0, le=1_048_576)
    session_strategy: ContextStrategy = "summarise"

    # Persistent memory: its own SQLite file, separate from sessions and models.
    memory_database_filename: str = "memory.db"
    memory_db_path: Path | None = None

    # Knowledge and RAG: SQLite (metadata + vectors + FTS5) plus stored source files.
    knowledge_database_filename: str = "knowledge.db"
    knowledge_db_path: Path | None = None
    knowledge_files_subdir: str = "knowledge_files"
    knowledge_files_dir: Path | None = None
    knowledge_max_upload_bytes: int = Field(default=20_971_520, ge=1024, le=536_870_912)
    knowledge_chunk_tokens: int = Field(default=300, ge=32, le=4096)
    knowledge_chunk_overlap_tokens: int = Field(default=50, ge=0, le=1024)
    knowledge_max_context_tokens: int = Field(default=1500, ge=64, le=32_768)
    knowledge_max_passages: int = Field(default=6, ge=1, le=50)
    knowledge_vector_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    knowledge_lexical_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    knowledge_min_score: float = Field(default=0.05, ge=0.0, le=1.0)

    # Local embeddings. "auto" uses llama.cpp when a model path and runtime exist,
    # otherwise the dependency-free hashing embedder.
    embedding_backend: EmbeddingBackend = "auto"
    embedding_model_path: Path | None = None
    embedding_dimensions: int = Field(default=384, ge=64, le=4096)
    embedding_threads: int = Field(default=0, ge=0, le=256)

    # Tool execution framework: SQLite audit/permissions/approvals, sandboxed
    # file roots, limits and timeouts. Tools never get shell or network access.
    tool_database_filename: str = "tools.db"
    tool_db_path: Path | None = None
    tool_files_subdir: str = "tool_files"
    tool_files_dir: Path | None = None
    tool_allowed_dirs: list[Path] = Field(default_factory=list)
    tool_timeout_seconds: float = Field(default=10.0, gt=0.0, le=300.0)
    tool_max_input_bytes: int = Field(default=65_536, ge=256, le=4_194_304)
    tool_max_output_bytes: int = Field(default=65_536, ge=256, le=4_194_304)
    tool_max_document_bytes: int = Field(default=2_097_152, ge=1024, le=134_217_728)
    tool_max_document_chars: int = Field(default=50_000, ge=256, le=2_000_000)
    tool_approval_ttl_seconds: float = Field(default=300.0, gt=0.0, le=86_400.0)

    # Training and fine-tuning laboratory: SQLite metadata plus dataset, run,
    # checkpoint and export folders under one configurable training directory.
    training_database_filename: str = "training.db"
    training_db_path: Path | None = None
    training_subdir: str = "training"
    training_dir: Path | None = None
    training_max_dataset_bytes: int = Field(default=2_097_152, ge=1024, le=67_108_864)
    training_max_records: int = Field(default=50_000, ge=2, le=500_000)
    training_max_record_chars: int = Field(default=32_768, ge=16, le=1_000_000)
    training_max_seq_length: int = Field(default=2048, ge=32, le=32_768)

    # Evaluation and benchmarking engine: SQLite metadata plus per-run isolated
    # knowledge/session stores and exported reports under one directory.
    evaluation_database_filename: str = "evaluation.db"
    evaluation_db_path: Path | None = None
    evaluation_subdir: str = "evaluation"
    evaluation_dir: Path | None = None
    evaluation_default_max_tokens: int = Field(default=160, ge=1, le=4096)
    evaluation_default_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    evaluation_default_seed: int = Field(default=42, ge=-1)
    evaluation_max_dataset_items: int = Field(default=500, ge=1, le=10_000)
    evaluation_max_dataset_bytes: int = Field(default=1_048_576, ge=1024, le=16_777_216)

    download_timeout_seconds: float = Field(default=30.0, gt=0.0, le=600.0)
    download_chunk_bytes: int = Field(default=1_048_576, ge=65536, le=67_108_864)

    hardware_cache_seconds: float = Field(default=30.0, ge=0.0)
    nvidia_smi_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)

    allowed_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost", "::1"])
    require_token: bool = False
    inference_api_key: SecretStr | None = Field(default=None, min_length=32)
    inference_requests_per_minute: int = Field(default=60, ge=1, le=100_000)
    startup_model: str | None = None
    token_filename: str = "secret.key"
    max_request_bytes: int = Field(default=1_048_576, ge=4096)

    cors_origins: list[str] = Field(default_factory=list)
    request_timeout_seconds: float = Field(default=120.0, gt=0.0, le=3600.0)

    # Task planning: SQLite task records and the worker that runs plans.
    tasks_database_filename: str = "tasks.db"
    tasks_db_path: Path | None = None
    tasks_max_steps: int = Field(default=8, ge=1, le=20)
    tasks_max_concurrent: int = Field(default=1, ge=1, le=8)

    @property
    def enforce_release_policy(self) -> bool:
        return (
            self.environment == "production"
            or self.allow_non_local_bind
            or self.inference_api_key is not None
        )

    @model_validator(mode="after")
    def _guard_service_access(self) -> Settings:
        if self.environment == "production":
            self.require_token = True
        if self.inference_api_key is not None:
            key = self.inference_api_key.get_secret_value()
            if not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
                raise ValueError("Use a separate printable API key without spaces")
            self.require_token = True
        return self

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in LOG_LEVELS:
            raise ValueError(f"log_level must be one of {', '.join(LOG_LEVELS)}")
        return level

    @field_validator("allowed_hosts")
    @classmethod
    def _normalise_hosts(cls, value: list[str]) -> list[str]:
        hosts: list[str] = []
        for raw in value:
            host = raw.strip().lower()
            if host.startswith("[") and host.endswith("]"):
                host = host[1:-1]
            if not host:
                continue
            if "*" in host:
                raise ValueError("allowed_hosts must list explicit host names, not wildcards")
            hosts.append(host)
        if not hosts:
            raise ValueError("allowed_hosts must contain at least one host")
        return hosts

    @field_validator("cors_origins")
    @classmethod
    def _normalise_cors_origins(cls, value: list[str]) -> list[str]:
        origins: list[str] = []
        for raw in value:
            origin = raw.strip().rstrip("/")
            if not origin:
                continue
            if origin == "*" or origin.lower() == "null":
                raise ValueError("cors_origins must list explicit origins, not wildcards")
            parsed = urlsplit(origin)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path not in {"", "/"}
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(f"cors_origins entry is not a valid origin: {raw!r}")
            normalised = f"{parsed.scheme}://{parsed.netloc}".lower()
            if normalised not in origins:
                origins.append(normalised)
        return origins

    @field_validator(
        "data_dir",
        "model_dir",
        "log_config_file",
        "session_db_path",
        "memory_db_path",
        "knowledge_db_path",
        "knowledge_files_dir",
        "embedding_model_path",
        "tool_db_path",
        "tool_files_dir",
        "training_db_path",
        "training_dir",
        "evaluation_db_path",
        "evaluation_dir",
        "tasks_db_path",
    )
    @classmethod
    def _expand_user(cls, value: Path | None) -> Path | None:
        return value.expanduser() if isinstance(value, Path) else value

    @field_validator("tool_allowed_dirs")
    @classmethod
    def _expand_tool_dirs(cls, value: list[Path]) -> list[Path]:
        return [Path(item).expanduser() for item in value if str(item).strip()]

    @model_validator(mode="after")
    def _validate_bind_address(self) -> Settings:
        if not is_loopback_host(self.host):
            if not self.allow_non_local_bind:
                raise ValueError(
                    "host must be a loopback address (127.0.0.1, localhost or ::1); "
                    "set allow_non_local_bind=true (and require_token=true) to override"
                )
            if not self.require_token:
                raise ValueError("allow_non_local_bind requires require_token=true")
        return self

    @model_validator(mode="after")
    def _validate_knowledge_limits(self) -> Settings:
        if self.knowledge_chunk_overlap_tokens >= self.knowledge_chunk_tokens:
            raise ValueError("knowledge_chunk_overlap_tokens must be less than chunk_tokens")
        if self.knowledge_vector_weight + self.knowledge_lexical_weight <= 0:
            raise ValueError("vector and lexical weights cannot both be zero")
        return self

    @property
    def database_path(self) -> Path:
        return self.data_dir / self.database_filename

    @property
    def session_database_path(self) -> Path:
        """Conversation database: ``MIE_SESSION_DB_PATH`` or ``<data_dir>/sessions.db``."""
        if self.session_db_path is not None:
            return Path(self.session_db_path).expanduser()
        return self.data_dir / self.session_database_filename

    @property
    def memory_database_path(self) -> Path:
        """Memory database: ``MIE_MEMORY_DB_PATH`` or ``<data_dir>/memory.db``."""
        if self.memory_db_path is not None:
            return Path(self.memory_db_path).expanduser()
        return self.data_dir / self.memory_database_filename

    @property
    def knowledge_database_path(self) -> Path:
        """Knowledge database: ``MIE_KNOWLEDGE_DB_PATH`` or ``<data_dir>/knowledge.db``."""
        if self.knowledge_db_path is not None:
            return Path(self.knowledge_db_path).expanduser()
        return self.data_dir / self.knowledge_database_filename

    @property
    def knowledge_files_directory(self) -> Path:
        """Stored source documents for re-indexing."""
        if self.knowledge_files_dir is not None:
            return Path(self.knowledge_files_dir).expanduser()
        return self.data_dir / self.knowledge_files_subdir

    @property
    def tool_database_path(self) -> Path:
        """Tool store: ``MIE_TOOL_DB_PATH`` or ``<data_dir>/tools.db``."""
        if self.tool_db_path is not None:
            return Path(self.tool_db_path).expanduser()
        return self.data_dir / self.tool_database_filename

    @property
    def tool_files_directory(self) -> Path:
        """Default approved directory for file tools."""
        if self.tool_files_dir is not None:
            return Path(self.tool_files_dir).expanduser()
        return self.data_dir / self.tool_files_subdir

    @property
    def training_database_path(self) -> Path:
        """Training lab store: ``MIE_TRAINING_DB_PATH`` or ``<data_dir>/training.db``."""
        if self.training_db_path is not None:
            return Path(self.training_db_path).expanduser()
        return self.data_dir / self.training_database_filename

    @property
    def training_directory(self) -> Path:
        """Root for registered datasets, run artefacts, checkpoints and exports."""
        if self.training_dir is not None:
            return Path(self.training_dir).expanduser()
        return self.data_dir / self.training_subdir

    @property
    def evaluation_database_path(self) -> Path:
        """Evaluation store: ``MIE_EVALUATION_DB_PATH`` or ``<data_dir>/evaluation.db``."""
        if self.evaluation_db_path is not None:
            return Path(self.evaluation_db_path).expanduser()
        return self.data_dir / self.evaluation_database_filename

    @property
    def evaluation_directory(self) -> Path:
        """Root for isolated evaluation stores, custom datasets and exported reports."""
        if self.evaluation_dir is not None:
            return Path(self.evaluation_dir).expanduser()
        return self.data_dir / self.evaluation_subdir

    @property
    def tasks_database_path(self) -> Path:
        """Task planner store: ``MIE_TASKS_DB_PATH`` or ``<data_dir>/tasks.db``."""
        if self.tasks_db_path is not None:
            return Path(self.tasks_db_path).expanduser()
        return self.data_dir / self.tasks_database_filename

    @property
    def model_directory(self) -> Path:
        """Where model files live: ``MIE_MODEL_DIR`` or ``<data_dir>/models``."""
        if self.model_dir is not None:
            return Path(self.model_dir).expanduser()
        return self.data_dir / self.model_subdir

    @property
    def token_path(self) -> Path:
        return self.data_dir / self.token_filename

    def ensure_directories(self) -> None:
        """Create the data, model and database directories."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_directory.mkdir(parents=True, exist_ok=True)
        self.tool_files_directory.mkdir(parents=True, exist_ok=True)
        self.training_directory.mkdir(parents=True, exist_ok=True)
        self.evaluation_directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls, resolve_config_file()),
            file_secret_settings,
        )


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings, read once."""
    return Settings()


def reset_settings_cache() -> None:
    """Drop cached settings (used by tests and the CLI when reloading)."""
    get_settings.cache_clear()


def describe_sources(settings: Settings) -> dict[str, Any]:
    """Small diagnostic payload for ``mie doctor`` and logs."""
    return {
        "environment": settings.environment,
        "data_dir": str(settings.data_dir),
        "database": str(settings.database_path),
        "models": str(settings.model_directory),
        "host": settings.host,
        "port": settings.port,
        "require_token": settings.require_token,
        "allowed_hosts": list(settings.allowed_hosts),
    }
