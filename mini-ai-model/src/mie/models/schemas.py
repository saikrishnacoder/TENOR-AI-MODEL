"""Model schemas: API contract, catalog entries and runtime status."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from mie.models.catalog import CatalogModel

CheckStatus = Literal["ok", "degraded", "error"]
ModelStatus = Literal["discovered", "missing"]
InstallStatus = Literal["missing", "downloaded", "loading", "loaded"]
DeviceName = Literal["cpu", "cuda", "auto"]


class ComponentCheck(BaseModel):
    status: CheckStatus
    detail: str


class HealthResponse(BaseModel):
    status: CheckStatus
    app_name: str
    version: str
    environment: str
    started_at: datetime
    uptime_seconds: float = Field(ge=0)
    checked_at: datetime
    checks: dict[str, ComponentCheck]


class OsInfo(BaseModel):
    system: str
    release: str
    version: str
    machine: str
    hostname: str


class PythonInfo(BaseModel):
    version: str
    implementation: str
    executable: str


class GitInfo(BaseModel):
    available: bool
    version: str | None = None
    reason: str | None = None


class CpuInfo(BaseModel):
    model: str | None = None
    physical_cores: int | None = None
    logical_cores: int = Field(ge=1)


class MemoryInfo(BaseModel):
    total_gb: float = Field(gt=0)
    available_gb: float = Field(ge=0)
    used_percent: float = Field(ge=0, le=100)


class DiskInfo(BaseModel):
    path: str
    total_gb: float = Field(gt=0)
    free_gb: float = Field(ge=0)
    used_percent: float = Field(ge=0, le=100)


class GpuDevice(BaseModel):
    index: int = Field(ge=0)
    name: str
    vram_total_mb: int = Field(gt=0)
    vram_used_mb: int | None = Field(default=None, ge=0)
    driver_version: str | None = None
    temperature_c: int | None = None
    utilization_percent: int | None = Field(default=None, ge=0, le=100)


class GpuInfo(BaseModel):
    """GPU facts exactly as reported by the driver.

    ``available`` is false and ``reason`` explains why whenever nvidia-smi
    cannot answer; no values are guessed.
    """

    available: bool
    tool: str = "nvidia-smi"
    cuda_driver_version: str | None = None
    devices: list[GpuDevice] = Field(default_factory=list)
    reason: str | None = None


class TorchInfo(BaseModel):
    installed: bool
    version: str | None = None
    cuda_available: bool | None = None
    cuda_version: str | None = None


class HardwareResponse(BaseModel):
    captured_at: datetime
    os: OsInfo
    python: PythonInfo
    git: GitInfo
    cpu: CpuInfo
    memory: MemoryInfo
    disk: DiskInfo
    gpu: GpuInfo
    torch: TorchInfo


class ModelRecord(BaseModel):
    id: int
    name: str
    path: str
    size_bytes: int = Field(ge=0)
    format: str | None = None
    status: ModelStatus
    created_at: datetime


class ModelListResponse(BaseModel):
    model_dir: str
    count: int = Field(ge=0)
    models: list[ModelRecord]


class CatalogEntryResponse(CatalogModel):
    installed: bool = False


class CatalogResponse(BaseModel):
    count: int = Field(ge=0)
    recommended: list[str] = Field(default_factory=list)
    models: list[CatalogEntryResponse]


class ResourceSnapshotResponse(BaseModel):
    captured_at: datetime
    process_rss_mb: float | None = None
    system_ram_total_gb: float
    system_ram_available_gb: float
    data_dir_free_gb: float
    logical_cores: int


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorBody


LifecycleState = Literal[
    "not_installed", "downloading", "installed", "loading", "ready", "unloading", "error"
]


class RuntimeStatusResponse(BaseModel):
    device: Literal["cpu", "cuda"]
    device_reason: str
    backend: str
    backend_available: bool
    backend_reason: str | None = None
    loaded_model: str | None = None
    model_dir: str
    threads: int = Field(ge=1)
    context_length: int = Field(gt=0)
    gpu_available: bool
    vram_total_mb: int | None = None
    inference_ready: bool = False
    model_state: LifecycleState | None = None
    runtime_error: str | None = None
    supports_gpu_offload: bool = False
    gpu_offload: bool | None = None
    cpu_available: bool = True
    cuda_available: bool = False


# ---- model manager ------------------------------------------------------


class ModelFileResponse(BaseModel):
    name: str
    url: str | None = None
    size_bytes: int = Field(gt=0)
    sha256: str | None = None


class ModelConfig(BaseModel):
    """Runtime parameters for one model, persisted and validated."""

    context_length: int = Field(default=4096, ge=128, le=1_048_576)
    threads: int = Field(default=4, ge=1, le=256)
    gpu_layers: int = Field(default=-1, ge=-1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    device: Literal["auto", "cpu", "cuda"] = "auto"


class AvailabilityCheck(BaseModel):
    name: Literal["source", "disk", "ram", "vram", "installation"]
    ok: bool
    detail: str


class AvailabilityResponse(BaseModel):
    can_download: bool
    can_run: bool
    checks: list[AvailabilityCheck]


class ModelSummaryResponse(BaseModel):
    model_id: str
    display_name: str
    family: str
    params_b: float
    quantization: str
    format: str
    size_bytes: int
    version: str
    licence_spdx: str
    licence_url: str
    source_url: str
    context_length: int
    min_ram_gb: float
    min_vram_mb: int
    recommended: bool
    notes: str | None = None
    state: LifecycleState
    detail: str | None = None
    installed: bool
    installed_version: str | None = None
    update_available: bool = False
    download_available: bool
    bytes_downloaded: int = 0
    total_bytes: int = 0
    percent: float = Field(default=0.0, ge=0.0, le=100.0)
    error_message: str | None = None


class ManagedModelListResponse(BaseModel):
    model_dir: str
    count: int = Field(ge=0)
    loaded_model: str | None = None
    models: list[ModelSummaryResponse]


class ModelDetailResponse(ModelSummaryResponse):
    files: list[ModelFileResponse] = Field(default_factory=list)
    availability: AvailabilityResponse
    config: ModelConfig
    expected_sha256: str | None = None
    observed_sha256: str | None = None
    installed_at: str | None = None
    verified_at: str | None = None
    installed_path: str | None = None


class DownloadProgressResponse(BaseModel):
    model_id: str
    state: LifecycleState
    bytes_downloaded: int = Field(default=0, ge=0)
    total_bytes: int = Field(default=0, ge=0)
    percent: float = Field(default=0.0, ge=0.0, le=100.0)
    bytes_per_second: float | None = None
    eta_seconds: float | None = None
    message: str | None = None
    error: str | None = None


class LoadResponse(BaseModel):
    model_id: str
    state: LifecycleState
    loaded: bool
    weights_in_memory: bool
    loader: str
    path: str
    size_bytes: int


class VerifyResponse(BaseModel):
    model_id: str
    state: LifecycleState
    sha256: str
    expected_sha256: str | None = None
    matched: bool | None
    verified_at: str
    detail: str


class StorageModelUsage(BaseModel):
    model_id: str
    state: LifecycleState
    tracked: bool
    size_bytes: int = Field(ge=0)
    partial_bytes: int = Field(ge=0, default=0)
    files: int = Field(ge=0, default=0)


class StorageResponse(BaseModel):
    model_dir: str
    exists: bool
    total_bytes: int = Field(ge=0)
    partial_bytes: int = Field(ge=0)
    free_gb: float | None = None
    total_gb: float | None = None
    quota_gb: float | None = None
    over_quota: bool = False
    models: list[StorageModelUsage] = Field(default_factory=list)
    untracked_bytes: int = Field(ge=0, default=0)
    untracked_files: int = Field(ge=0, default=0)


class DiscoveredFile(BaseModel):
    path: str
    size_bytes: int = Field(ge=0)
    model_id: str | None = None
    tracked: bool


class DiscoveryResponse(BaseModel):
    model_dir: str
    found: int = Field(ge=0)
    tracked: int = Field(ge=0)
    untracked: int = Field(ge=0)
    missing: list[str] = Field(default_factory=list)
    files: list[DiscoveredFile] = Field(default_factory=list)


class UninstallResponse(BaseModel):
    model_id: str
    removed_bytes: int = Field(ge=0)
    state: LifecycleState
