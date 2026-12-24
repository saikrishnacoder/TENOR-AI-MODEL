"""Model manager: registry, storage, downloads and the model lifecycle.

One object owns everything that happens to model files on this machine:

* catalog metadata is synced into the SQLite registry;
* downloads are explicit (``start_download`` / ``download``) and resumable,
  never automatic;
* every state change goes through :class:`ModelLifecycle`, which rejects
  illegal moves;
* ``load`` verifies the installation and hands the model to the attached
  loader (the inference engine's runtime); without a loader it stops at
  ``ready`` with ``weights_in_memory: false``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from mie.config.settings import Settings
from mie.core.exceptions import (
    ModelBusyError,
    ModelDownloadCancelledError,
    ModelDownloadUnavailableError,
    ModelIntegrityError,
    ModelLifecycleError,
    ModelNotFoundError,
    ModelStorageError,
)
from mie.models.catalog import Catalog, CatalogFile, CatalogModel, catalogue_records, load_catalog
from mie.models.downloader import Downloader, part_path, sha256_file
from mie.models.lifecycle import ModelLifecycle, ModelState
from mie.models.registry import MODEL_SUFFIXES, ModelRegistry, utc_timestamp
from mie.models.release import require_reviewed_model
from mie.models.schemas import (
    AvailabilityCheck,
    AvailabilityResponse,
    DiscoveredFile,
    DiscoveryResponse,
    DownloadProgressResponse,
    LoadResponse,
    ManagedModelListResponse,
    ModelConfig,
    ModelDetailResponse,
    ModelFileResponse,
    ModelSummaryResponse,
    StorageModelUsage,
    StorageResponse,
    UninstallResponse,
    VerifyResponse,
)

logger = logging.getLogger("mie.models.manager")

DISK_RESERVE_BYTES = 256 * 1024 * 1024
LOADER_NAME = "integrity-check"
HardwareProvider = Callable[[], Any]


class ModelLoader(Protocol):
    """A runtime that turns a verified installation into loaded weights."""

    weights_in_memory: bool

    def load(self, model_id: str, path: Path, config: ModelConfig) -> str:
        """Load the model and return the loader name; raise on failure."""

    def unload(self, model_id: str) -> None: ...


@dataclass(frozen=True)
class LoadedModel:
    model_id: str
    path: Path
    size_bytes: int
    loader: str
    weights_in_memory: bool
    loaded_at: str


@dataclass
class _Job:
    cancel: threading.Event = field(default_factory=threading.Event)
    started: float = field(default_factory=time.monotonic)
    thread: threading.Thread | None = None
    finished: bool = False
    message: str | None = None
    error: str | None = None

    @property
    def running(self) -> bool:
        return not self.finished and self.thread is not None and self.thread.is_alive()


def manifest_digest(digests: list[tuple[str, str]]) -> str:
    """Digest of ``name``/``sha256`` pairs, used as the installation manifest."""
    lines = "\n".join(f"{digest}  {name}" for name, digest in sorted(digests))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def _percent(done: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round(min(100.0, max(0.0, done * 100.0 / total)), 1)


class ModelManager:
    def __init__(
        self,
        settings: Settings,
        *,
        registry: ModelRegistry | None = None,
        catalog: Catalog | None = None,
        downloader: Downloader | None = None,
        hardware_provider: HardwareProvider | None = None,
        loader: ModelLoader | None = None,
    ) -> None:
        self.settings = settings
        self.model_dir = settings.model_directory
        self.registry = registry or ModelRegistry(settings.database_path)
        self.catalog = catalog or load_catalog()
        self.lifecycle = ModelLifecycle(self.registry)
        self.downloader = downloader or Downloader(
            timeout=settings.download_timeout_seconds,
            chunk_bytes=settings.download_chunk_bytes,
        )
        self._hardware_provider: HardwareProvider = hardware_provider or self._detect_hardware
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}
        self._loaded: LoadedModel | None = None
        self.loader = loader
        self._initialize()

    # ---- setup -----------------------------------------------------------
    def _detect_hardware(self) -> Any:
        # Imported lazily: hardware detection imports mie.models.schemas, which
        # would re-enter this module through the package __init__ at startup.
        from mie.hardware.detector import detect_hardware

        return detect_hardware(self.settings)

    def _initialize(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.registry.initialize()
        self.registry.sync_catalog(catalogue_records(self.catalog))
        recovered = self.lifecycle.recover_interrupted()
        if recovered:
            logger.warning("Marked interrupted model operations as errors: %s", recovered)

    @property
    def loaded_model(self) -> LoadedModel | None:
        return self._loaded

    def reconcile_runtime(self) -> None:
        """Clear stale resident states when starting a new inference runtime."""
        with self._lock:
            for row in self.registry.states_in((ModelState.READY.value,)):
                model_id = row["model_id"]
                if self._loaded and self._loaded.model_id == model_id:
                    continue
                entry = self.catalog.by_id(model_id)
                if entry is None:
                    continue
                ok, detail = self._installation_ok(entry)
                if not ok:
                    self.registry.set_status(model_id, "missing")
                    self.registry.set_install_error(model_id, detail)
                    self.lifecycle.transition(model_id, ModelState.ERROR, detail=detail)
                    continue
                self.lifecycle.transition(
                    model_id, ModelState.UNLOADING, detail="runtime restarted"
                )
                self.registry.set_status(model_id, "downloaded")
                self.lifecycle.transition(model_id, ModelState.INSTALLED, detail="not loaded")

    def _entry(self, model_id: str) -> CatalogModel:
        entry = self.catalog.by_id(model_id)
        if entry is None:
            raise ModelNotFoundError(f"unknown model id {model_id!r}", model_id=model_id)
        return entry

    def _model_path(self, entry: CatalogModel) -> Path:
        from mie.utils.paths import safe_join  # noqa: PLC0415 — avoids import cycle

        return safe_join(self.model_dir, entry.model_id)

    def _file_path(self, entry: CatalogModel, file: CatalogFile) -> Path:
        from mie.utils.paths import safe_join  # noqa: PLC0415

        return safe_join(self.model_dir, entry.model_id, file.name)

    # ---- catalog and discovery ------------------------------------------
    def state(self, model_id: str) -> ModelState:
        self._entry(model_id)
        return self.lifecycle.current(model_id)

    def list_models(self) -> ManagedModelListResponse:
        models = [self._summary(entry) for entry in self.catalog.models]
        models.sort(key=lambda item: (not item.installed, item.params_b, item.model_id))
        return ManagedModelListResponse(
            model_dir=str(self.model_dir),
            count=len(models),
            loaded_model=self._loaded.model_id if self._loaded else None,
            models=models,
        )

    def summary(self, model_id: str) -> ModelSummaryResponse:
        return self._summary(self._entry(model_id))

    def describe(self, model_id: str) -> ModelDetailResponse:
        entry = self._entry(model_id)
        summary = self._summary(entry)
        installed = self.registry.installed(model_id)
        return ModelDetailResponse(
            **summary.model_dump(),
            files=[
                ModelFileResponse(
                    name=file.name, url=file.url, size_bytes=file.size_bytes, sha256=file.sha256
                )
                for file in entry.files
            ],
            availability=self.availability(model_id),
            config=self.get_config(model_id),
            expected_sha256=self._expected_manifest(entry),
            observed_sha256=installed["sha256"] if installed else None,
            installed_at=installed["installed_at"] if installed else None,
            verified_at=installed["verified_at"] if installed else None,
            installed_path=installed["path"] if installed else None,
        )

    def _summary(self, entry: CatalogModel) -> ModelSummaryResponse:
        row = self.lifecycle.row(entry.model_id)
        installed = self.registry.installed(entry.model_id)
        state = ModelState(row["state"]) if row else ModelState.NOT_INSTALLED
        installed_version = installed["version"] if installed else None
        downloaded = row["bytes_downloaded"] if row else 0
        total = row["total_bytes"] if row else 0
        return ModelSummaryResponse(
            model_id=entry.model_id,
            display_name=entry.display_name,
            family=entry.family,
            params_b=entry.params_b,
            quantization=entry.quantization,
            format=entry.format,
            size_bytes=entry.size_bytes,
            version=entry.version,
            licence_spdx=entry.licence_spdx,
            licence_url=entry.licence_url,
            source_url=entry.source_url,
            context_length=entry.context_length,
            min_ram_gb=entry.min_ram_gb,
            min_vram_mb=entry.min_vram_mb,
            recommended=entry.recommended,
            notes=entry.notes,
            state=state.value,
            detail=row["detail"] if row else None,
            installed=installed is not None,
            installed_version=installed_version,
            update_available=bool(
                installed is not None and installed_version and installed_version != entry.version
            ),
            download_available=entry.download_available,
            bytes_downloaded=downloaded or 0,
            total_bytes=total or 0,
            percent=_percent(downloaded or 0, total or 0),
            error_message=installed["error_message"] if installed else None,
        )

    def discover(self) -> DiscoveryResponse:
        """List model files on disk and reconcile them with the registry."""
        self.registry.sync_from_directory(self.model_dir, recursive=True)
        expected: dict[str, str] = {}
        for entry in self.catalog.models:
            for file in entry.files:
                expected[str(self._file_path(entry, file)).lower()] = entry.model_id

        found: list[DiscoveredFile] = []
        for path in sorted(self.model_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in MODEL_SUFFIXES:
                continue
            key = str(path).lower()
            model_id = expected.get(key)
            if model_id is None:
                model_id = path.parent.name if self.catalog.by_id(path.parent.name) else None
            found.append(
                DiscoveredFile(
                    path=str(path),
                    size_bytes=path.stat().st_size,
                    model_id=model_id,
                    tracked=key in expected,
                )
            )

        missing: list[str] = []
        for row in self.registry.list_installed():
            entry = self.catalog.by_id(row["model_id"])
            if entry is None:
                continue
            for file in entry.files:
                if not self._file_path(entry, file).is_file():
                    missing.append(file.name)

        tracked = sum(1 for item in found if item.tracked)
        return DiscoveryResponse(
            model_dir=str(self.model_dir),
            found=len(found),
            tracked=tracked,
            untracked=len(found) - tracked,
            missing=missing,
            files=found,
        )

    # ---- configuration ---------------------------------------------------
    def default_config(self, entry: CatalogModel) -> ModelConfig:
        return ModelConfig(
            context_length=min(entry.context_length, 8192),
            threads=max(1, min(8, os.cpu_count() or 4)),
            gpu_layers=-1,
        )

    def get_config(self, model_id: str) -> ModelConfig:
        entry = self._entry(model_id)
        stored = self.registry.load_config(model_id)
        if stored is None:
            return self.default_config(entry)
        return ModelConfig.model_validate(stored)

    def set_config(self, model_id: str, config: ModelConfig) -> ModelConfig:
        entry = self._entry(model_id)
        validated = ModelConfig.model_validate(config.model_dump())
        if validated.context_length > entry.context_length:
            raise ModelLifecycleError(
                f"context_length {validated.context_length} exceeds the model maximum "
                f"{entry.context_length}",
                model_id=model_id,
                max=entry.context_length,
            )
        self.registry.save_config(model_id, validated.model_dump())
        return validated

    # ---- availability ----------------------------------------------------
    def _hardware(self) -> Any | None:
        try:
            return self._hardware_provider()
        except Exception as exc:  # hardware probing must never break the manager
            logger.warning("Hardware probe failed for availability check: %s", exc)
            return None

    def _installation_files(self, entry: CatalogModel) -> list[tuple[CatalogFile, Path]]:
        return [(file, self._file_path(entry, file)) for file in entry.files]

    def _installation_ok(self, entry: CatalogModel) -> tuple[bool, str]:
        files = self._installation_files(entry)
        if files:
            missing = [file.name for file, path in files if not path.is_file()]
            if missing:
                return False, f"missing file(s): {', '.join(missing)}"
            wrong = [file.name for file, path in files if path.stat().st_size != file.size_bytes]
            if wrong:
                return False, f"size mismatch for: {', '.join(wrong)}"
            return True, f"{len(files)} file(s) present with expected size"
        installed = self.registry.installed(entry.model_id)
        if installed and Path(installed["path"]).is_file():
            return True, "installed file present (legacy layout)"
        return False, "model is not installed"

    def _required_bytes(self, entry: CatalogModel) -> int:
        needed = 0
        for file, path in self._installation_files(entry):
            if path.is_file() and path.stat().st_size == file.size_bytes:
                continue
            partial = part_path(path)
            have = partial.stat().st_size if partial.is_file() else 0
            needed += max(0, file.size_bytes - have)
        return needed

    def _check_disk(self, entry: CatalogModel) -> AvailabilityCheck:
        needed = self._required_bytes(entry)
        try:
            usage = shutil.disk_usage(self.model_dir)
        except OSError as exc:
            return AvailabilityCheck(name="disk", ok=False, detail=f"cannot read free space: {exc}")
        from mie.utils.paths import humanize_bytes  # noqa: PLC0415

        if usage.free < needed + DISK_RESERVE_BYTES:
            return AvailabilityCheck(
                name="disk",
                ok=False,
                detail=(
                    f"{humanize_bytes(needed)} needed, {humanize_bytes(usage.free)} free "
                    f"(keeps a {humanize_bytes(DISK_RESERVE_BYTES)} reserve)"
                ),
            )
        quota = self.settings.storage_quota_gb
        if quota is not None:
            used = self._directory_bytes()
            limit = int(quota * 1024**3)
            if used + needed > limit:
                return AvailabilityCheck(
                    name="disk",
                    ok=False,
                    detail=f"storage quota of {humanize_bytes(limit)} would be exceeded",
                )
        return AvailabilityCheck(
            name="disk", ok=True, detail=f"{humanize_bytes(needed)} to download, enough free space"
        )

    def availability(self, model_id: str) -> AvailabilityResponse:
        entry = self._entry(model_id)
        checks: list[AvailabilityCheck] = []

        if entry.download_available:
            checks.append(
                AvailabilityCheck(
                    name="source",
                    ok=True,
                    detail=f"{len(entry.files)} verifiable file(s) in the catalog",
                )
            )
        else:
            checks.append(
                AvailabilityCheck(
                    name="source",
                    ok=False,
                    detail=(
                        "no verified download source in the catalog; "
                        "add the file URL and checksum before downloading"
                    ),
                )
            )

        checks.append(self._check_disk(entry))

        hardware = self._hardware()
        if hardware is None:
            checks.append(
                AvailabilityCheck(name="ram", ok=False, detail="hardware could not be probed")
            )
            checks.append(
                AvailabilityCheck(name="vram", ok=False, detail="hardware could not be probed")
            )
        else:
            total_gb = float(hardware.memory.total_gb)
            checks.append(
                AvailabilityCheck(
                    name="ram",
                    ok=total_gb >= entry.min_ram_gb,
                    detail=f"{total_gb:.1f} GB system RAM, {entry.min_ram_gb:g} GB required",
                )
            )
            devices = hardware.gpu.devices if hardware.gpu.available else []
            if entry.min_vram_mb <= 0:
                checks.append(
                    AvailabilityCheck(name="vram", ok=True, detail="no GPU memory required")
                )
            elif not devices:
                checks.append(
                    AvailabilityCheck(
                        name="vram",
                        ok=True,
                        detail="no CUDA GPU detected; the CPU path uses system RAM",
                    )
                )
            else:
                best = max(device.vram_total_mb for device in devices)
                checks.append(
                    AvailabilityCheck(
                        name="vram",
                        ok=best >= entry.min_vram_mb,
                        detail=f"{best} MB VRAM, {entry.min_vram_mb} MB requested",
                    )
                )

        installed_ok, installed_detail = self._installation_ok(entry)
        checks.append(
            AvailabilityCheck(name="installation", ok=installed_ok, detail=installed_detail)
        )

        by_name = {check.name: check for check in checks}
        return AvailabilityResponse(
            can_download=by_name["source"].ok and by_name["disk"].ok,
            can_run=by_name["installation"].ok and by_name["ram"].ok and by_name["vram"].ok,
            checks=checks,
        )

    # ---- downloads -------------------------------------------------------
    def _ensure_space(self, entry: CatalogModel) -> None:
        check = self._check_disk(entry)
        if not check.ok:
            raise ModelStorageError(check.detail, model_id=entry.model_id)

    def download(
        self, model_id: str, *, cancel: threading.Event | None = None
    ) -> DownloadProgressResponse:
        """Download every catalog file for ``model_id`` (blocking)."""
        entry = self._entry(model_id)
        if self.settings.enforce_release_policy:
            require_reviewed_model(entry)
        if not entry.download_available:
            raise ModelDownloadUnavailableError(
                "the catalog entry has no verified download source",
                model_id=model_id,
                source_url=entry.source_url,
            )
        if self._loaded and self._loaded.model_id == model_id:
            raise ModelBusyError("unload the model before re-downloading it", model_id=model_id)
        self._ensure_space(entry)

        self.lifecycle.transition(
            model_id,
            ModelState.DOWNLOADING,
            detail="starting download",
            downloaded=0,
            total=entry.size_bytes,
        )
        completed = 0
        results: list[tuple[CatalogFile, Path, str]] = []
        try:
            for file in entry.files:
                target = self._file_path(entry, file)
                if target.is_file() and target.stat().st_size == file.size_bytes:
                    digest = sha256_file(target)
                    if file.sha256 is None or digest == file.sha256:
                        completed += file.size_bytes
                        results.append((file, target, digest))
                        self.lifecycle.progress(model_id, completed, entry.size_bytes)
                        continue
                base = completed

                def on_progress(done: int, _total: int, base: int = base) -> None:
                    self.lifecycle.progress(model_id, base + done, entry.size_bytes)

                result = self.downloader.download(
                    url=file.url or "",
                    target=target,
                    expected_size=file.size_bytes,
                    expected_sha256=file.sha256,
                    progress=on_progress,
                    cancel=cancel,
                )
                completed += result.size_bytes
                results.append((file, target, result.sha256))
                self.lifecycle.progress(model_id, completed, entry.size_bytes)
        except ModelDownloadCancelledError as exc:
            self.lifecycle.transition(
                model_id,
                ModelState.NOT_INSTALLED,
                detail="download cancelled; the partial file is kept for resume",
            )
            raise exc
        except Exception as exc:
            detail = str(exc) or exc.__class__.__name__
            self.lifecycle.transition(model_id, ModelState.ERROR, detail=detail)
            self.registry.set_install_error(model_id, detail)
            logger.warning("Download of %s failed: %s", model_id, detail)
            raise

        total = sum(file.size_bytes for file in entry.files)
        digest = manifest_digest([(file.name, sha) for file, _path, sha in results])
        verified_at = utc_timestamp()
        self.registry.record_installed(
            model_id,
            self._model_path(entry),
            total,
            verified_at=verified_at,
            sha256=digest,
            version=entry.version,
            licence_spdx=entry.licence_spdx,
            source_url=entry.source_url,
        )
        self.lifecycle.transition(
            model_id,
            ModelState.INSTALLED,
            detail=f"{len(entry.files)} file(s) installed and verified",
            downloaded=total,
            total=total,
        )
        return self.download_status(model_id)

    def start_download(self, model_id: str) -> DownloadProgressResponse:
        """Start a background download; poll ``download_status`` for progress."""
        entry = self._entry(model_id)
        if self.settings.enforce_release_policy:
            require_reviewed_model(entry)
        if not entry.download_available:
            raise ModelDownloadUnavailableError(
                "the catalog entry has no verified download source",
                model_id=model_id,
                source_url=entry.source_url,
            )
        with self._lock:
            current = self.lifecycle.current(model_id)
            if current == ModelState.DOWNLOADING:
                raise ModelBusyError("a download is already in progress", model_id=model_id)
            if current == ModelState.READY:
                raise ModelBusyError("unload the model before re-downloading it", model_id=model_id)
            self._ensure_space(entry)
            self.lifecycle.transition(
                model_id,
                ModelState.DOWNLOADING,
                detail="starting download",
                downloaded=0,
                total=entry.size_bytes,
            )
            job = _Job()
            self._jobs[model_id] = job

        def run() -> None:
            try:
                self.download(model_id, cancel=job.cancel)
                job.message = "download complete"
            except ModelDownloadCancelledError:
                job.message = "download cancelled"
            except Exception as exc:  # already persisted as error state
                job.error = str(exc) or exc.__class__.__name__
            finally:
                job.finished = True

        job.thread = threading.Thread(target=run, name=f"mie-download-{model_id}", daemon=True)
        job.thread.start()
        return self.download_status(model_id)

    def download_status(self, model_id: str) -> DownloadProgressResponse:
        self._entry(model_id)
        row = self.lifecycle.row(model_id)
        state = ModelState(row["state"]) if row else ModelState.NOT_INSTALLED
        done = int(row["bytes_downloaded"] or 0) if row else 0
        total = int(row["total_bytes"] or 0) if row else 0
        job = self._jobs.get(model_id)
        rate: float | None = None
        eta: float | None = None
        if job is not None and job.running and done:
            elapsed = max(1e-6, time.monotonic() - job.started)
            rate = done / elapsed
            if rate > 0 and total > done:
                eta = (total - done) / rate
        return DownloadProgressResponse(
            model_id=model_id,
            state=state.value,
            bytes_downloaded=done,
            total_bytes=total,
            percent=_percent(done, total),
            bytes_per_second=round(rate, 1) if rate is not None else None,
            eta_seconds=round(eta, 1) if eta is not None else None,
            message=job.message if job else None,
            error=(job.error if job and job.error else None)
            or (row["detail"] if row and state == ModelState.ERROR else None),
        )

    def cancel_download(self, model_id: str) -> DownloadProgressResponse:
        self._entry(model_id)
        job = self._jobs.get(model_id)
        state = self.lifecycle.current(model_id)
        if job is None or not job.running or state != ModelState.DOWNLOADING:
            raise ModelBusyError("no download is in progress", model_id=model_id)
        job.cancel.set()
        if job.thread is not None:
            job.thread.join(timeout=30)
        return self.download_status(model_id)

    # ---- loading ---------------------------------------------------------
    def load(self, model_id: str) -> LoadResponse:
        entry = self._entry(model_id)
        if self.settings.enforce_release_policy:
            require_reviewed_model(entry)
        state = self.lifecycle.current(model_id)
        if state not in (ModelState.INSTALLED, ModelState.ERROR):
            raise ModelLifecycleError(
                f"model must be installed before loading (current: {state.value})",
                model_id=model_id,
                current=state.value,
            )
        ok, detail = self._installation_ok(entry)
        if not ok:
            if state != ModelState.ERROR:
                self.lifecycle.transition(model_id, ModelState.ERROR, detail=detail)
            raise ModelIntegrityError(detail, model_id=model_id)
        if state == ModelState.ERROR:
            self.lifecycle.transition(
                model_id, ModelState.INSTALLED, detail="files present; recovered from error"
            )
        with self._lock:
            if self._loaded and self._loaded.model_id != model_id:
                raise ModelBusyError(
                    f"unload {self._loaded.model_id!r} first",
                    model_id=model_id,
                    loaded=self._loaded.model_id,
                )
        path = self._model_path(entry)
        if self.settings.enforce_release_policy:
            # Pass the exact checked file, never a directory where a larger
            # unrelated GGUF could be selected by the runtime.
            path = self._file_path(entry, entry.files[0])
            if sha256_file(path) != entry.files[0].sha256:
                self.lifecycle.transition(model_id, ModelState.ERROR, detail="checksum mismatch")
                raise ModelIntegrityError("Checkpoint checksum mismatch", model_id=model_id)
        self.lifecycle.transition(model_id, ModelState.LOADING, detail="checking files")
        size = sum(file.size_bytes for file in entry.files)
        loader_name = LOADER_NAME
        resident = False
        if self.loader is not None:
            try:
                loader_name = self.loader.load(model_id, path, self.get_config(model_id))
                resident = bool(self.loader.weights_in_memory)
            except Exception as exc:
                with self._lock:
                    self._loaded = None
                self.lifecycle.transition(
                    model_id,
                    ModelState.ERROR,
                    detail=str(exc) or exc.__class__.__name__,
                )
                raise
        self._loaded = LoadedModel(
            model_id=model_id,
            path=path,
            size_bytes=size,
            loader=loader_name,
            weights_in_memory=resident,
            loaded_at=utc_timestamp(),
        )
        self.registry.set_status(model_id, "loaded")
        self.lifecycle.transition(
            model_id,
            ModelState.READY,
            detail=(
                f"weights loaded by {loader_name}"
                if resident
                else "files verified; the inference backend attaches at generation time"
            ),
        )
        return LoadResponse(
            model_id=model_id,
            state=ModelState.READY.value,
            loaded=True,
            weights_in_memory=resident,
            loader=loader_name,
            path=str(path),
            size_bytes=size,
        )

    def unload(self, model_id: str) -> LoadResponse:
        entry = self._entry(model_id)
        state = self.lifecycle.current(model_id)
        if state != ModelState.READY or self._loaded is None or self._loaded.model_id != model_id:
            raise ModelLifecycleError(
                f"model is not loaded (current: {state.value})",
                model_id=model_id,
                current=state.value,
            )
        self.lifecycle.transition(model_id, ModelState.UNLOADING, detail="releasing model")
        if self.loader is not None:
            try:
                self.loader.unload(model_id)
            except Exception as exc:
                with self._lock:
                    self._loaded = None
                self.lifecycle.transition(
                    model_id, ModelState.ERROR, detail=str(exc) or exc.__class__.__name__
                )
                raise
        self.registry.set_status(model_id, "downloaded")
        with self._lock:
            self._loaded = None
        self.lifecycle.transition(model_id, ModelState.INSTALLED, detail="not loaded")
        return LoadResponse(
            model_id=model_id,
            state=ModelState.INSTALLED.value,
            loaded=False,
            weights_in_memory=False,
            loader=LOADER_NAME,
            path=str(self._model_path(entry)),
            size_bytes=sum(file.size_bytes for file in entry.files),
        )

    # ---- integrity and storage ------------------------------------------
    def _expected_manifest(self, entry: CatalogModel) -> str | None:
        if not entry.files or any(file.sha256 is None for file in entry.files):
            return None
        return manifest_digest([(file.name, file.sha256 or "") for file in entry.files])

    def verify(self, model_id: str) -> VerifyResponse:
        entry = self._entry(model_id)
        state = self.lifecycle.current(model_id)
        if state in (ModelState.NOT_INSTALLED, ModelState.DOWNLOADING):
            raise ModelLifecycleError(
                "model is not installed", model_id=model_id, current=state.value
            )
        digests: list[tuple[str, str]] = []
        expected_missing = False
        for file, path in self._installation_files(entry):
            if not path.is_file():
                self.registry.set_install_error(model_id, f"missing file {file.name}")
                if state != ModelState.ERROR:
                    self.lifecycle.transition(
                        model_id, ModelState.ERROR, detail=f"missing file {file.name}"
                    )
                return VerifyResponse(
                    model_id=model_id,
                    state=ModelState.ERROR.value,
                    sha256="",
                    expected_sha256=file.sha256,
                    matched=False,
                    verified_at=utc_timestamp(),
                    detail=f"missing file {file.name}; reinstall the model",
                )
            digest = sha256_file(path)
            digests.append((file.name, digest))
            if file.sha256 is None:
                expected_missing = True
            elif digest.lower() != file.sha256.lower():
                self.registry.set_install_error(model_id, f"checksum mismatch for {file.name}")
                self.registry.set_status(model_id, "missing")
                if state != ModelState.ERROR:
                    self.lifecycle.transition(
                        model_id, ModelState.ERROR, detail=f"checksum mismatch for {file.name}"
                    )
                return VerifyResponse(
                    model_id=model_id,
                    state=ModelState.ERROR.value,
                    sha256=digest,
                    expected_sha256=file.sha256,
                    matched=False,
                    verified_at=utc_timestamp(),
                    detail=(
                        f"{file.name} does not match the catalog checksum; "
                        "delete and download it again"
                    ),
                )

        observed = manifest_digest(digests)
        verified_at = utc_timestamp()
        self.registry.update_verification(model_id, observed, verified_at=verified_at)
        self.registry.set_install_error(model_id, None)
        if state == ModelState.ERROR:
            self.lifecycle.transition(model_id, ModelState.INSTALLED, detail="verification passed")
        matched: bool | None = None if expected_missing else True
        detail = (
            "integrity verified against the catalog checksums"
            if matched
            else "no upstream checksum published; the observed digest was recorded"
        )
        return VerifyResponse(
            model_id=model_id,
            state=self.lifecycle.current(model_id).value,
            sha256=observed,
            expected_sha256=self._expected_manifest(entry),
            matched=matched,
            verified_at=verified_at,
            detail=detail,
        )

    def _directory_bytes(self) -> int:
        if not self.model_dir.exists():
            return 0
        return sum(path.stat().st_size for path in self.model_dir.rglob("*") if path.is_file())

    def storage(self) -> StorageResponse:
        models: list[StorageModelUsage] = []
        tracked_dirs: set[str] = set()
        total = 0
        partial = 0
        for entry in self.catalog.models:
            directory = self._model_path(entry)
            files = 0
            size = 0
            partial_bytes = 0
            if directory.is_dir():
                tracked_dirs.add(str(directory).lower())
                for path in directory.rglob("*"):
                    if not path.is_file():
                        continue
                    if path.name.endswith(".part"):
                        partial_bytes += path.stat().st_size
                    else:
                        files += 1
                        size += path.stat().st_size
            total += size
            partial += partial_bytes
            models.append(
                StorageModelUsage(
                    model_id=entry.model_id,
                    state=self.lifecycle.current(entry.model_id).value,
                    tracked=self.registry.installed(entry.model_id) is not None,
                    size_bytes=size,
                    partial_bytes=partial_bytes,
                    files=files,
                )
            )

        untracked_files = 0
        untracked_bytes = 0
        if self.model_dir.is_dir():
            for path in self.model_dir.rglob("*"):
                if not path.is_file() or path.name.endswith(".part"):
                    continue
                parent = str(path.parent).lower()
                if any(parent.startswith(root) for root in tracked_dirs):
                    continue
                untracked_files += 1
                untracked_bytes += path.stat().st_size

        free_gb: float | None = None
        total_gb: float | None = None
        try:
            usage = shutil.disk_usage(self.model_dir)
            free_gb = round(usage.free / 1024**3, 2)
            total_gb = round(usage.total / 1024**3, 2)
        except OSError:
            pass
        quota = self.settings.storage_quota_gb
        return StorageResponse(
            model_dir=str(self.model_dir),
            exists=self.model_dir.is_dir(),
            total_bytes=total,
            partial_bytes=partial,
            free_gb=free_gb,
            total_gb=total_gb,
            quota_gb=quota,
            over_quota=bool(quota is not None and (total + partial) > quota * 1024**3),
            models=models,
            untracked_bytes=untracked_bytes,
            untracked_files=untracked_files,
        )

    def uninstall(self, model_id: str) -> UninstallResponse:
        entry = self._entry(model_id)
        state = self.lifecycle.current(model_id)
        if state == ModelState.DOWNLOADING:
            raise ModelBusyError("cancel the download before uninstalling", model_id=model_id)
        if state == ModelState.READY:
            raise ModelBusyError("unload the model before uninstalling", model_id=model_id)

        removed = 0
        directory = self._model_path(entry)
        from mie.utils.paths import is_within  # noqa: PLC0415

        if is_within(directory, self.model_dir) and directory.is_dir():
            removed = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
            shutil.rmtree(directory)
        elif directory.is_file():
            removed = directory.stat().st_size
            directory.unlink()

        installed = self.registry.installed(model_id)
        if installed:
            legacy = Path(installed["path"])
            if legacy.is_file() and is_within(legacy, self.model_dir):
                removed += legacy.stat().st_size
                legacy.unlink()

        self.registry.remove_installation(model_id)
        self.registry.remove_config(model_id)
        self.lifecycle.reset(model_id)
        with self._lock:
            self._jobs.pop(model_id, None)
            if self._loaded and self._loaded.model_id == model_id:
                self._loaded = None
        return UninstallResponse(
            model_id=model_id, removed_bytes=removed, state=ModelState.NOT_INSTALLED.value
        )
