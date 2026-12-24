"""Typed contracts for the MIE Training and Fine-Tuning Laboratory.

Ownership, dataset, run, checkpoint, comparison and export shapes live here so
validation is identical for the Python manager and the local REST API.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

MAX_OWNER_LENGTH = 128
MAX_NAME_LENGTH = 120
MAX_LICENCE_LENGTH = 160
MAX_SOURCE_LENGTH = 1024
MAX_DESCRIPTION_LENGTH = 2000

DatasetFormat = Literal["jsonl", "json", "csv", "txt", "md"]
Technique = Literal["lora", "qlora"]


def utc_now() -> datetime:
    return datetime.now(UTC)


def ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def validate_owner_id(value: str) -> str:
    owner = value.strip()
    if not owner:
        raise ValueError("owner_id must not be empty")
    if len(owner) > MAX_OWNER_LENGTH:
        raise ValueError(f"owner_id must be at most {MAX_OWNER_LENGTH} characters")
    if any(ord(ch) < 32 or ch == "\x7f" for ch in owner):
        raise ValueError("owner_id must not contain control characters")
    return owner


def validate_name(value: str) -> str:
    name = value.strip()
    if not name:
        raise ValueError("name must not be empty")
    if len(name) > MAX_NAME_LENGTH:
        raise ValueError(f"name must be at most {MAX_NAME_LENGTH} characters")
    if any(ord(ch) < 32 for ch in name):
        raise ValueError("name must not contain control characters")
    return name


def validate_short_text(value: str, field: str, limit: int) -> str:
    text = value.strip()
    if not text:
        raise ValueError(f"{field} must not be empty")
    if len(text) > limit:
        raise ValueError(f"{field} must be at most {limit} characters")
    if any(ord(ch) < 32 for ch in text):
        raise ValueError(f"{field} must not contain control characters")
    return text


class DatasetStatus(StrEnum):
    VALID = "valid"
    INVALID = "invalid"


class RunStatus(StrEnum):
    PLANNED = "planned"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class DatasetValidation(BaseModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    record_count: int = 0
    unique_records: int = 0
    duplicate_records: int = 0
    total_chars: int = 0
    min_chars: int = 0
    avg_chars: float = 0.0
    max_chars: int = 0
    record_schemas: list[str] = Field(default_factory=list)
    estimated_train_records: int = 0
    estimated_validation_records: int = 0


class DatasetRecord(BaseModel):
    dataset_id: str
    owner_id: str
    name: str
    filename: str
    format: DatasetFormat
    licence: str
    source: str
    rights_confirmed_at: datetime | None = None
    description: str = ""
    size_bytes: int = Field(ge=0)
    content_sha256: str
    record_count: int = Field(ge=0)
    status: DatasetStatus = DatasetStatus.VALID
    validation: DatasetValidation
    created_at: datetime
    updated_at: datetime


class DatasetRightsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rights_confirmed: StrictBool


class FormattedExample(BaseModel):
    index: int
    text: str
    chars: int = Field(ge=0)


class DatasetPreview(BaseModel):
    dataset: DatasetRecord
    examples: list[FormattedExample]
    total_examples: int = Field(ge=0)
    format_style: str = "chat"


class BaseModelSpec(BaseModel):
    model_id: str
    display_name: str
    model_family: str
    backend: Literal["tiny_lora", "hf_peft"]
    params_b: float = Field(gt=0)
    context_length: int = Field(ge=16)
    techniques: list[Technique]
    licence_spdx: str
    licence_url: str
    source_url: str
    repo_id: str | None = None
    notes: str = ""
    builtin: bool = True


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_model_id: str = "mie-tiny-lm-v1"
    technique: Technique = "lora"
    lora_rank: int = Field(default=4, ge=1, le=64)
    lora_alpha: float = Field(default=8.0, gt=0.0, le=256.0)
    lora_dropout: float = Field(default=0.0, ge=0.0, le=0.5)
    learning_rate: float = Field(default=0.5, gt=0.0, le=2.0)
    epochs: int = Field(default=10, ge=1, le=100)
    batch_size: int = Field(default=8, ge=1, le=256)
    max_seq_length: int = Field(default=128, ge=16, le=32768)
    max_steps: int = Field(default=200, ge=1, le=10000)
    checkpoint_every: int = Field(default=50, ge=1, le=1000)
    weight_decay: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int = Field(default=42, ge=0, le=4_294_967_295)
    validation_fraction: float = Field(default=0.2, ge=0.05, le=0.5)

    @field_validator("base_model_id")
    @classmethod
    def _strip_base_model(cls, value: str) -> str:
        model_id = value.strip()
        if not model_id:
            raise ValueError("base_model_id must not be empty")
        return model_id


class HardwareAssessment(BaseModel):
    compatible: bool
    backend: str
    device: str
    technique: Technique
    base_model_id: str
    gpu_name: str | None = None
    gpu_vram_total_mb: float | None = None
    gpu_vram_free_mb: float | None = None
    required_vram_mb: float | None = None
    torch_installed: bool = False
    cuda_available: bool = False
    missing_packages: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)
    safe_alternative: str


class TrainingProgress(BaseModel):
    percent: float = Field(default=0.0, ge=0.0, le=100.0)
    current_step: int = Field(default=0, ge=0)
    total_steps: int = Field(default=0, ge=0)
    current_epoch: int = Field(default=0, ge=0)
    total_epochs: int = Field(default=0, ge=0)
    examples_seen: int = Field(default=0, ge=0)
    tokens_seen: int = Field(default=0, ge=0)


class TrainingMetrics(BaseModel):
    base_val_loss: float | None = None
    base_val_perplexity: float | None = None
    base_val_accuracy: float | None = None
    train_loss: float | None = None
    val_loss: float | None = None
    val_perplexity: float | None = None
    val_accuracy: float | None = None
    improvement_vs_base: float | None = None
    steps_completed: int = 0
    train_examples: int = 0
    validation_examples: int = 0
    tokens_seen: int = 0
    trainable_parameters: int = 0
    train_seconds: float = 0.0
    eval_seconds: float = 0.0


class TrainingRun(BaseModel):
    run_id: str
    owner_id: str
    name: str
    dataset_id: str
    dataset_name: str
    dataset_licence: str
    dataset_source: str
    dataset_sha256: str
    base_model_id: str
    base_model_name: str
    base_model_licence: str
    base_model_source: str
    technique: Technique
    status: RunStatus
    config: TrainingConfig
    hardware: HardwareAssessment
    progress: TrainingProgress
    metrics: TrainingMetrics | None = None
    error: str | None = None
    adapter_path: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class RunCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str
    name: str
    dataset_id: str
    config: TrainingConfig = Field(default_factory=TrainingConfig)

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return validate_name(value)


class DatasetList(BaseModel):
    items: list[DatasetRecord]
    total: int = Field(ge=0)


class RunList(BaseModel):
    items: list[TrainingRun]
    total: int = Field(ge=0)


class CheckpointRecord(BaseModel):
    checkpoint_id: int
    run_id: str
    step: int = Field(ge=0)
    epoch: int = Field(ge=0)
    filename: str
    size_bytes: int = Field(ge=0)
    sha256: str
    train_loss: float
    val_loss: float
    val_perplexity: float
    val_accuracy: float
    is_best: bool = False
    created_at: datetime


class CheckpointList(BaseModel):
    run_id: str
    items: list[CheckpointRecord]
    best_step: int | None = None


class LogRecord(BaseModel):
    log_id: int
    run_id: str
    level: str
    message: str
    step: int = Field(ge=0)
    epoch: int = Field(ge=0)
    created_at: datetime


class LogPage(BaseModel):
    run_id: str
    items: list[LogRecord]
    total: int = Field(ge=0)


class ComparisonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str
    run_ids: list[str] = Field(min_length=1, max_length=20)

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)

    @field_validator("run_ids")
    @classmethod
    def _unique_runs(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("run_ids must not contain empty ids")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("run_ids must not contain duplicates")
        return cleaned


class ComparisonRow(BaseModel):
    run_id: str
    name: str
    base_model_id: str
    base_model_name: str
    technique: Technique
    lora_rank: int
    lora_alpha: float
    status: RunStatus
    base_val_loss: float | None = None
    val_loss: float | None = None
    val_perplexity: float | None = None
    val_accuracy: float | None = None
    improvement_vs_base: float | None = None
    trainable_parameters: int = 0
    train_seconds: float = 0.0
    dataset_id: str
    dataset_sha256: str


class ComparisonResult(BaseModel):
    comparable: bool
    reason: str | None = None
    dataset_id: str | None = None
    dataset_sha256: str | None = None
    evaluation: str
    rows: list[ComparisonRow]
    best_run_id: str | None = None


class AdapterExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str
    checkpoint_step: int | None = Field(default=None, ge=0)

    @field_validator("owner_id")
    @classmethod
    def _owner(cls, value: str) -> str:
        return validate_owner_id(value)


class AdapterExport(BaseModel):
    run_id: str
    checkpoint_step: int
    filename: str
    path: str
    size_bytes: int = Field(ge=0)
    sha256: str
    format: str
    base_model_id: str
    base_model_licence: str
    dataset_id: str
    dataset_licence: str
    created_at: datetime


class TrainingStatus(BaseModel):
    dataset_rights_required: bool = False
    base_models: list[BaseModelSpec]
    training_directory: str
    optional_runtime: dict[str, bool]
    hardware_summary: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
