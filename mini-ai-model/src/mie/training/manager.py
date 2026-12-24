"""TrainingManager: datasets, compatibility, LoRA/QLoRA runs, checkpoints and exports.

State is persisted in SQLite; artefacts live under the configurable training
directory. Dataset, run, checkpoint and export ids are always checked against
the requesting owner, so one owner cannot inspect or export another's work.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Any

from mie.config.settings import Settings
from mie.core.exceptions import (
    TrainingCheckpointNotFoundError,
    TrainingConfigError,
    TrainingDatasetError,
    TrainingDatasetNotFoundError,
    TrainingExecutionError,
    TrainingExportError,
    TrainingRunNotFoundError,
    TrainingStateError,
    TrainingStoreError,
)
from mie.training.datasets import (
    ParsedDataset,
    format_record,
    parse_and_validate,
    split_records,
)
from mie.training.hardware import (
    TrainingHardwareAssessor,
    get_base_model,
    load_base_models,
)
from mie.training.hf_peft import HFCallbacks, train_hf_lora
from mie.training.schemas import (
    MAX_DESCRIPTION_LENGTH,
    MAX_LICENCE_LENGTH,
    MAX_SOURCE_LENGTH,
    AdapterExport,
    BaseModelSpec,
    CheckpointList,
    CheckpointRecord,
    ComparisonRequest,
    ComparisonResult,
    ComparisonRow,
    DatasetList,
    DatasetPreview,
    DatasetRecord,
    DatasetRightsRequest,
    DatasetStatus,
    FormattedExample,
    HardwareAssessment,
    LogPage,
    RunCreateRequest,
    RunList,
    RunStatus,
    TrainingConfig,
    TrainingMetrics,
    TrainingProgress,
    TrainingRun,
    TrainingStatus,
    utc_now,
    validate_name,
    validate_owner_id,
    validate_short_text,
)
from mie.training.store import SQLiteTrainingStore
from mie.training.tiny_lora import (
    EvalMetrics,
    evaluate_adapter,
    load_adapter,
    train_tiny_lora,
)

RUN_DIR_PATTERN = re.compile(r"^run_[0-9a-f]{12}$")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _owner(value: str) -> str:
    try:
        return validate_owner_id(value)
    except ValueError as exc:
        raise TrainingConfigError(str(exc)) from exc


def _name(value: str) -> str:
    try:
        return validate_name(value)
    except ValueError as exc:
        raise TrainingConfigError(str(exc)) from exc


def _text(value: str, field: str, limit: int) -> str:
    try:
        return validate_short_text(value, field, limit)
    except ValueError as exc:
        raise TrainingConfigError(str(exc)) from exc


def _description(value: str) -> str:
    text = value.strip()
    if len(text) > MAX_DESCRIPTION_LENGTH:
        raise TrainingConfigError(
            f"description must be at most {MAX_DESCRIPTION_LENGTH} characters"
        )
    if any(ord(ch) < 32 and ch not in "\n\t" for ch in text):
        raise TrainingConfigError("description must not contain control characters")
    return text


def _digest_artifact(path: Path) -> tuple[int, str]:
    if path.is_file():
        return path.stat().st_size, _sha256_file(path)
    if not path.is_dir():
        raise TrainingStoreError("Adapter artefact is missing")
    digest = hashlib.sha256()
    total = 0
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = child.relative_to(path).as_posix().encode("utf-8")
        data = child.read_bytes()
        digest.update(relative + b"\0")
        digest.update(hashlib.sha256(data).digest())
        total += len(data)
    return total, digest.hexdigest()


class TrainingManager:
    """Owner-scoped façade for the MIE Training and Fine-Tuning Laboratory."""

    def __init__(
        self,
        settings: Settings,
        *,
        store: SQLiteTrainingStore | None = None,
        assessor: TrainingHardwareAssessor | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or SQLiteTrainingStore(settings.training_database_path)
        self.assessor = assessor or TrainingHardwareAssessor(settings)
        self.root = settings.training_directory
        for name in ("datasets", "runs", "exports"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self._active_lock = threading.Lock()
        self._active_runs: set[str] = set()

    # ------------------------------------------------------------------ helpers

    def _relative(self, path: Path) -> str:
        base = self.root.resolve()
        resolved = path.resolve()
        if not resolved.is_relative_to(base):
            raise TrainingStoreError("Training artefact escapes the training directory")
        return resolved.relative_to(base).as_posix()

    def _resolve(self, relative: str) -> Path:
        base = self.root.resolve()
        candidate = (base / relative).resolve()
        if not candidate.is_relative_to(base):
            raise TrainingStoreError("Stored training artefact path is unsafe")
        return candidate

    def _new_id(self, prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex[:12]}"

    def _dataset_bytes(self, record: DatasetRecord) -> bytes:
        relative = self.store.get_dataset_storage_path(record.owner_id, record.dataset_id)
        if relative is None:
            raise TrainingDatasetNotFoundError(
                f"Dataset '{record.dataset_id}' has no stored content",
                dataset_id=record.dataset_id,
            )
        path = self._resolve(relative)
        try:
            return path.read_bytes()
        except OSError as exc:
            raise TrainingDatasetError(
                f"Stored dataset file cannot be read: {exc}",
                dataset_id=record.dataset_id,
            ) from exc

    def _parse_record(self, record: DatasetRecord, content: bytes) -> ParsedDataset:
        try:
            parsed = parse_and_validate(
                content,
                record.filename,
                max_bytes=self.settings.training_max_dataset_bytes,
                max_records=self.settings.training_max_records,
                max_record_chars=self.settings.training_max_record_chars,
            )
        except TrainingDatasetError as exc:
            return ParsedDataset(
                format=record.format,
                validation=record.validation.model_copy(
                    update={"valid": False, "errors": [*record.validation.errors, str(exc)]}
                ),
            )
        if _sha256_bytes(content) != record.content_sha256:
            validation = parsed.validation.model_copy(
                update={
                    "valid": False,
                    "errors": [
                        *parsed.validation.errors,
                        "stored dataset checksum does not match the registered content",
                    ],
                }
            )
            parsed.validation = validation
        return parsed

    def validate_dataset(self, owner_id: str, dataset_id: str) -> DatasetRecord:
        owner = _owner(owner_id)
        record = self.store.get_dataset(owner, dataset_id)
        if record is None:
            raise TrainingDatasetNotFoundError(
                f"Dataset '{dataset_id}' was not found",
                dataset_id=dataset_id,
            )
        try:
            content = self._dataset_bytes(record)
            parsed = self._parse_record(record, content)
        except TrainingDatasetError as exc:
            content = b""
            parsed = ParsedDataset(
                format=record.format,
                validation=record.validation.model_copy(
                    update={"valid": False, "errors": [str(exc)]}
                ),
            )
        validation = parsed.validation
        updated = record.model_copy(
            update={
                "record_count": validation.record_count,
                "status": DatasetStatus.VALID if validation.valid else DatasetStatus.INVALID,
                "validation": validation,
                "updated_at": utc_now(),
            }
        )
        self.store.update_dataset(updated)
        return updated

    def _require_valid_dataset(
        self, owner: str, dataset_id: str
    ) -> tuple[DatasetRecord, ParsedDataset]:
        record = self.validate_dataset(owner, dataset_id)
        if not record.validation.valid:
            raise TrainingDatasetError(
                "Dataset failed validation: " + "; ".join(record.validation.errors),
                dataset_id=dataset_id,
                errors=record.validation.errors,
                warnings=record.validation.warnings,
            )
        parsed = self._parse_record(record, self._dataset_bytes(record))
        return record, parsed

    # ------------------------------------------------------------------ datasets

    def register_dataset(
        self,
        owner_id: str,
        *,
        name: str,
        filename: str,
        content: bytes,
        licence: str,
        source: str,
        description: str = "",
        rights_confirmed: bool = False,
    ) -> DatasetRecord:
        owner = _owner(owner_id)
        dataset_name = _name(name)
        licence_text = _text(licence, "licence", MAX_LICENCE_LENGTH)
        source_text = _text(source, "source", MAX_SOURCE_LENGTH)
        description_text = _description(description)

        parsed = parse_and_validate(
            content,
            filename,
            max_bytes=self.settings.training_max_dataset_bytes,
            max_records=self.settings.training_max_records,
            max_record_chars=self.settings.training_max_record_chars,
        )
        if not parsed.validation.valid:
            raise TrainingDatasetError(
                "Dataset validation failed: " + "; ".join(parsed.validation.errors),
                errors=parsed.validation.errors,
                warnings=parsed.validation.warnings,
            )
        safe_name = filename.replace("\\", "/").split("/")[-1].strip()
        suffix = Path(safe_name).suffix.lower()
        dataset_id = self._new_id("ds")
        relative = f"datasets/{dataset_id}{suffix}"
        target = self._resolve(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f"{target.name}.tmp-{uuid.uuid4().hex}")
        try:
            temporary.write_bytes(content)
            os.replace(temporary, target)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise TrainingDatasetError(f"Unable to store dataset file: {exc}") from exc

        now = utc_now()
        record = DatasetRecord(
            dataset_id=dataset_id,
            owner_id=owner,
            name=dataset_name,
            filename=safe_name,
            format=parsed.format,
            licence=licence_text,
            source=source_text,
            rights_confirmed_at=now if rights_confirmed is True else None,
            description=description_text,
            size_bytes=len(content),
            content_sha256=_sha256_bytes(content),
            record_count=parsed.validation.record_count,
            status=DatasetStatus.VALID,
            validation=parsed.validation,
            created_at=now,
            updated_at=now,
        )
        try:
            self.store.create_dataset(record, relative)
        except Exception:
            target.unlink(missing_ok=True)
            raise
        return record

    def get_dataset(self, owner_id: str, dataset_id: str) -> DatasetRecord:
        owner = _owner(owner_id)
        record = self.store.get_dataset(owner, dataset_id)
        if record is None:
            raise TrainingDatasetNotFoundError(
                f"Dataset '{dataset_id}' was not found", dataset_id=dataset_id
            )
        return record

    def set_dataset_rights(self, dataset_id: str, request: DatasetRightsRequest) -> DatasetRecord:
        record = self.get_dataset(request.owner_id, dataset_id)
        if request.content_sha256 != record.content_sha256:
            raise TrainingStateError("Dataset checksum changed. Review the current dataset.")
        if (
            request.rights_confirmed
            and _sha256_bytes(self._dataset_bytes(record)) != record.content_sha256
        ):
            raise TrainingStateError("The stored file differs from the registered dataset.")
        self.store.set_dataset_rights(record, request.rights_confirmed, utc_now())
        return self.get_dataset(record.owner_id, dataset_id)

    def require_dataset_rights(self, run: TrainingRun) -> DatasetRecord:
        record = self.get_dataset(run.owner_id, run.dataset_id)
        if self.settings.enforce_release_policy and (
            not record.rights_confirmed_at
            or record.content_sha256 != run.dataset_sha256
            or record.licence != run.dataset_licence
            or record.source != run.dataset_source
        ):
            raise TrainingStateError(
                "Confirm permission in Training > Datasets before training or exporting.",
                dataset_id=record.dataset_id,
            )
        return record

    def list_datasets(self, owner_id: str) -> DatasetList:
        owner = _owner(owner_id)
        items = self.store.list_datasets(owner)
        return DatasetList(items=items, total=len(items))

    def preview_dataset(
        self,
        owner_id: str,
        dataset_id: str,
        *,
        limit: int = 5,
        style: str = "chat",
    ) -> DatasetPreview:
        owner = _owner(owner_id)
        if limit < 1 or limit > 20:
            raise TrainingConfigError("limit must be between 1 and 20")
        if style not in {"chat", "plain"}:
            raise TrainingConfigError("style must be 'chat' or 'plain'")
        record = self.get_dataset(owner, dataset_id)
        content = self._dataset_bytes(record)
        parsed = self._parse_record(record, content)
        examples = [
            FormattedExample(
                index=index,
                text=format_record(item, style),
                chars=len(format_record(item, style)),
            )
            for index, item in enumerate(parsed.records[:limit], start=1)
        ]
        return DatasetPreview(
            dataset=record,
            examples=examples,
            total_examples=len(parsed.records),
            format_style=style,
        )

    # ----------------------------------------------------------------------- runs

    def create_run(self, request: RunCreateRequest) -> TrainingRun:
        owner = _owner(request.owner_id)
        name = _name(request.name)
        dataset, _parsed = self._require_valid_dataset(owner, request.dataset_id)
        config = request.config
        spec = get_base_model(config.base_model_id)
        hardware = self.assessor.assess(config)
        run_id = self._new_id("run")
        now = utc_now()
        run = TrainingRun(
            run_id=run_id,
            owner_id=owner,
            name=name,
            dataset_id=dataset.dataset_id,
            dataset_name=dataset.name,
            dataset_licence=dataset.licence,
            dataset_source=dataset.source,
            dataset_sha256=dataset.content_sha256,
            base_model_id=spec.model_id,
            base_model_name=spec.display_name,
            base_model_licence=spec.licence_spdx,
            base_model_source=spec.source_url,
            technique=config.technique,
            status=RunStatus.PLANNED,
            config=config,
            hardware=hardware,
            progress=TrainingProgress(total_epochs=config.epochs),
            created_at=now,
        )
        self.store.create_run(run)
        self.store.add_log(
            owner_id=owner,
            run_id=run_id,
            level="INFO",
            message=(
                f"Run planned: base={spec.model_id}, technique={config.technique}, "
                f"dataset={dataset.dataset_id} ({dataset.licence}), "
                f"compatible={hardware.compatible}. No training has started."
            ),
        )
        if not hardware.compatible:
            self.store.add_log(
                owner_id=owner,
                run_id=run_id,
                level="WARNING",
                message=(
                    "Incompatible on this machine: "
                    + "; ".join(hardware.blocking_reasons)
                    + f" Safe alternative: {hardware.safe_alternative}"
                ),
            )
        return run

    def get_run(self, owner_id: str, run_id: str) -> TrainingRun:
        owner = _owner(owner_id)
        run = self.store.get_run(owner, run_id)
        if run is None:
            raise TrainingRunNotFoundError(f"Training run '{run_id}' was not found", run_id=run_id)
        return run

    def list_runs(self, owner_id: str, *, dataset_id: str | None = None) -> RunList:
        owner = _owner(owner_id)
        items = self.store.list_runs(owner, dataset_id=dataset_id)
        return RunList(items=items, total=len(items))

    def queue_run(self, owner_id: str, run_id: str) -> TrainingRun:
        owner = _owner(owner_id)
        run = self.get_run(owner, run_id)
        if run.status is not RunStatus.PLANNED:
            raise TrainingStateError(
                f"Run '{run_id}' is {run.status.value}; only a planned run can be started",
                run_id=run_id,
                status=run.status.value,
            )
        if self._active_lock.locked():
            raise TrainingStateError(
                "Another training run is already active on this engine; wait for it to "
                "finish before starting another",
                run_id=run_id,
            )
        self.require_dataset_rights(run)
        dataset, _parsed = self._require_valid_dataset(owner, run.dataset_id)
        if dataset.content_sha256 != run.dataset_sha256:
            raise TrainingStateError(
                "The registered dataset content changed after this run was planned; "
                "create a new run against the current dataset version",
                run_id=run_id,
                dataset_id=dataset.dataset_id,
            )
        hardware = self.assessor.assess(run.config)
        run = run.model_copy(update={"hardware": hardware, "error": None})
        self.store.update_run(run)
        self.assessor.require_compatible(hardware)
        run = run.model_copy(update={"status": RunStatus.QUEUED})
        self.store.update_run(run)
        self.store.add_log(
            owner_id=owner,
            run_id=run_id,
            level="INFO",
            message=(
                f"Run explicitly queued on {hardware.device} "
                f"({hardware.gpu_name or 'CPU'}); max_steps={run.config.max_steps}"
            ),
        )
        return run

    def start_run(self, owner_id: str, run_id: str) -> TrainingRun:
        """Queue and execute a run synchronously; failures mark the run failed."""
        owner = _owner(owner_id)
        self.queue_run(owner, run_id)
        self._execute(owner, run_id, raise_errors=True)
        return self.get_run(owner, run_id)

    def process_queued_run(self, owner_id: str, run_id: str) -> None:
        """Execute a queued run in a worker/background task, recording failures."""
        owner = _owner(owner_id)
        self._execute(owner, run_id, raise_errors=False)

    def _execute(self, owner: str, run_id: str, *, raise_errors: bool) -> None:
        if not self._active_lock.acquire(blocking=False):
            busy = self.get_run(owner, run_id)
            if busy.status is RunStatus.QUEUED:
                busy = busy.model_copy(
                    update={
                        "status": RunStatus.FAILED,
                        "error": "Another training run was already active on this engine",
                        "finished_at": utc_now(),
                    }
                )
                self.store.update_run(busy)
                self.store.add_log(
                    owner_id=owner,
                    run_id=run_id,
                    level="ERROR",
                    message="Run failed: another training run was already active",
                )
            if raise_errors:
                raise TrainingStateError(
                    "Another training run is already active on this engine", run_id=run_id
                )
            return
        self._active_runs.add(run_id)
        run = self.get_run(owner, run_id)
        run_dir = self.root / "runs" / run_id
        try:
            if run.status is not RunStatus.QUEUED:
                raise TrainingStateError(
                    f"Run '{run_id}' is {run.status.value}; expected queued",
                    run_id=run_id,
                    status=run.status.value,
                )
            self.require_dataset_rights(run)
            dataset, parsed = self._require_valid_dataset(owner, run.dataset_id)
            if dataset.content_sha256 != run.dataset_sha256:
                raise TrainingStateError("Dataset content changed after the run was queued")
            spec = get_base_model(run.config.base_model_id)
            run = run.model_copy(
                update={
                    "status": RunStatus.RUNNING,
                    "started_at": utc_now(),
                    "finished_at": None,
                    "error": None,
                    "adapter_path": None,
                    "metrics": None,
                    "progress": TrainingProgress(total_epochs=run.config.epochs),
                }
            )
            self.store.update_run(run)
            run_dir.mkdir(parents=True, exist_ok=True)
            self.store.add_log(
                owner_id=owner,
                run_id=run_id,
                level="INFO",
                message=(
                    f"Run started: {spec.display_name} ({spec.backend}), "
                    f"technique={run.config.technique}"
                ),
            )
            train_records, val_records, duplicates_removed = split_records(
                parsed.records,
                seed=run.config.seed,
                validation_fraction=run.config.validation_fraction,
            )
            if duplicates_removed:
                self.store.add_log(
                    owner_id=owner,
                    run_id=run_id,
                    level="WARNING",
                    message=(
                        f"Removed {duplicates_removed} duplicate record(s) before splitting; "
                        "duplicates never cross train/validation"
                    ),
                )
            self.store.add_log(
                owner_id=owner,
                run_id=run_id,
                level="INFO",
                message=(
                    f"Split: {len(train_records)} train / {len(val_records)} validation "
                    f"(seed={run.config.seed}, validation_fraction="
                    f"{run.config.validation_fraction})"
                ),
            )
            metadata = {
                "run_id": run_id,
                "run_name": run.name,
                "dataset_id": run.dataset_id,
                "dataset_name": run.dataset_name,
                "dataset_licence": run.dataset_licence,
                "dataset_source": run.dataset_source,
                "dataset_sha256": run.dataset_sha256,
                "base_model_id": run.base_model_id,
                "base_model_name": run.base_model_name,
                "base_model_licence": run.base_model_licence,
                "base_model_source": run.base_model_source,
                "created_at": run.created_at.isoformat(),
            }
            metrics = self._run_backend(
                owner=owner,
                run=run,
                spec=spec,
                train_records=train_records,
                val_records=val_records,
                run_dir=run_dir,
                metadata=metadata,
                val_parsed=val_records,
            )
            best = self.store.get_checkpoint(owner, run_id)
            finished = utc_now()
            progress = run.progress.model_copy(
                update={
                    "percent": 100.0,
                    "current_step": metrics.steps_completed,
                    "total_steps": metrics.steps_completed,
                    "examples_seen": metrics.train_examples,
                    "tokens_seen": metrics.tokens_seen,
                }
            )
            run = run.model_copy(
                update={
                    "status": RunStatus.COMPLETED,
                    "metrics": metrics,
                    "progress": progress,
                    "finished_at": finished,
                    "adapter_path": best.filename if best else None,
                }
            )
            self.store.update_run(run)
            self.store.add_log(
                owner_id=owner,
                run_id=run_id,
                level="INFO",
                message=(
                    f"Run completed in {metrics.train_seconds:.2f}s: "
                    f"base_val_loss={metrics.base_val_loss}, val_loss={metrics.val_loss}, "
                    f"val_ppl={metrics.val_perplexity}, improvement_vs_base="
                    f"{metrics.improvement_vs_base}, steps={metrics.steps_completed}, "
                    f"best_checkpoint={best.filename if best else 'none'}"
                ),
                step=metrics.steps_completed,
            )
        except Exception as exc:
            try:
                failed = self.get_run(owner, run_id)
                message = (
                    str(exc)
                    if isinstance(
                        exc,
                        (
                            TrainingExecutionError,
                            TrainingConfigError,
                            TrainingDatasetError,
                            TrainingStateError,
                        ),
                    )
                    else f"{type(exc).__name__}: {exc}"
                )
                failed = failed.model_copy(
                    update={
                        "status": RunStatus.FAILED,
                        "error": message,
                        "finished_at": utc_now(),
                    }
                )
                self.store.update_run(failed)
                self.store.add_log(
                    owner_id=owner,
                    run_id=run_id,
                    level="ERROR",
                    message=f"Run failed: {message}",
                    step=failed.progress.current_step,
                    epoch=failed.progress.current_epoch,
                )
            except Exception:
                pass
            if raise_errors:
                if isinstance(exc, TrainingExecutionError):
                    raise
                raise TrainingExecutionError(f"Training run failed: {exc}", run_id=run_id) from exc
        finally:
            self._active_runs.discard(run_id)
            self._active_lock.release()

    def _run_backend(
        self,
        *,
        owner: str,
        run: TrainingRun,
        spec: BaseModelSpec,
        train_records: list[dict[str, Any]],
        val_records: list[dict[str, Any]],
        run_dir: Path,
        metadata: dict[str, Any],
        val_parsed: list[dict[str, Any]],
    ) -> TrainingMetrics:
        checkpoints_dir = run_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        last_progress_persist = {"step": 0}
        progress_interval = max(1, run.config.max_steps // 100)

        def persist_progress(progress: TrainingProgress) -> None:
            nonlocal run
            run = run.model_copy(update={"progress": progress})
            self.store.update_run(run)

        def on_log(level: str, message: str, step: int, epoch: int) -> None:
            self.store.add_log(
                owner_id=owner,
                run_id=run.run_id,
                level=level,
                message=message,
                step=step,
                epoch=epoch,
            )

        def on_progress(
            step: int,
            total: int,
            epoch: int,
            total_epochs: int,
            examples_seen: int,
            tokens_seen: int,
            percent: float,
        ) -> None:
            progress = TrainingProgress(
                percent=max(0.0, min(100.0, percent)),
                current_step=step,
                total_steps=total,
                current_epoch=epoch,
                total_epochs=total_epochs,
                examples_seen=examples_seen,
                tokens_seen=tokens_seen,
            )
            if step == total or step - last_progress_persist["step"] >= progress_interval:
                last_progress_persist["step"] = step
                persist_progress(progress)
            else:
                nonlocal run
                run = run.model_copy(update={"progress": progress})

        def store_checkpoint(
            step: int,
            epoch: int,
            artifact: Path,
            train_loss: float,
            val_eval: EvalMetrics,
            is_best: bool,
        ) -> None:
            relative = self._relative(artifact)
            size_bytes, digest = _digest_artifact(artifact)
            self.store.add_checkpoint(
                owner_id=owner,
                run_id=run.run_id,
                step=step,
                epoch=epoch,
                filename=relative,
                size_bytes=size_bytes,
                sha256=digest,
                train_loss=train_loss,
                val_loss=val_eval.loss,
                val_perplexity=val_eval.perplexity,
                val_accuracy=val_eval.accuracy,
                is_best=is_best,
                created_at=utc_now(),
            )

        if spec.backend == "tiny_lora":

            def on_checkpoint(checkpoint: Any) -> None:
                target = checkpoints_dir / f"step_{checkpoint.step:05d}.json"
                temporary = target.with_name(f"{target.name}.tmp-{uuid.uuid4().hex}")
                try:
                    temporary.write_text(
                        json.dumps(
                            checkpoint.payload,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        ),
                        encoding="utf-8",
                    )
                    os.replace(temporary, target)
                except OSError as exc:
                    temporary.unlink(missing_ok=True)
                    raise TrainingExecutionError(f"Unable to write checkpoint: {exc}") from exc
                store_checkpoint(
                    checkpoint.step,
                    checkpoint.epoch,
                    target,
                    checkpoint.train_loss,
                    EvalMetrics(
                        loss=checkpoint.val_loss,
                        perplexity=checkpoint.val_perplexity,
                        accuracy=checkpoint.val_accuracy,
                    ),
                    checkpoint.is_best,
                )

            try:
                result = train_tiny_lora(
                    train_records,
                    val_records,
                    base_model_id=spec.model_id,
                    lora_rank=run.config.lora_rank,
                    lora_alpha=run.config.lora_alpha,
                    learning_rate=run.config.learning_rate,
                    epochs=run.config.epochs,
                    batch_size=run.config.batch_size,
                    max_seq_length=run.config.max_seq_length,
                    max_steps=run.config.max_steps,
                    checkpoint_every=run.config.checkpoint_every,
                    weight_decay=run.config.weight_decay,
                    seed=run.config.seed,
                    metadata=metadata,
                    on_checkpoint=on_checkpoint,
                    on_log=on_log,
                    on_progress=on_progress,
                )
            except TrainingExecutionError:
                raise
            except Exception as exc:
                raise TrainingExecutionError(f"Tiny LoRA training failed: {exc}") from exc
            return TrainingMetrics(
                base_val_loss=result.base_eval.loss,
                base_val_perplexity=result.base_eval.perplexity,
                base_val_accuracy=result.base_eval.accuracy,
                train_loss=result.train_loss,
                val_loss=result.final_eval.loss,
                val_perplexity=result.final_eval.perplexity,
                val_accuracy=result.final_eval.accuracy,
                improvement_vs_base=result.base_eval.loss - result.final_eval.loss,
                steps_completed=result.steps_completed,
                train_examples=result.train_examples,
                validation_examples=result.validation_examples,
                tokens_seen=result.tokens_seen,
                trainable_parameters=result.trainable_parameters,
                train_seconds=round(result.train_seconds, 4),
                eval_seconds=round(result.eval_seconds, 4),
            )

        def hf_on_checkpoint(
            step: int,
            epoch: int,
            artifact: Path,
            train_loss: float,
            val_eval: EvalMetrics,
            is_best: bool,
        ) -> None:
            store_checkpoint(step, epoch, artifact, train_loss, val_eval, is_best)

        try:
            hf_result = train_hf_lora(
                train_records,
                val_records,
                run.config,
                spec,
                run_dir,
                HFCallbacks(
                    on_checkpoint=hf_on_checkpoint,
                    on_log=on_log,
                    on_progress=on_progress,
                ),
            )
        except Exception as exc:
            raise TrainingExecutionError(f"Hugging Face/PEFT training failed: {exc}") from exc
        return TrainingMetrics(
            base_val_loss=hf_result.base_eval.loss,
            base_val_perplexity=hf_result.base_eval.perplexity,
            base_val_accuracy=hf_result.base_eval.accuracy,
            train_loss=hf_result.train_loss,
            val_loss=hf_result.final_eval.loss,
            val_perplexity=hf_result.final_eval.perplexity,
            val_accuracy=hf_result.final_eval.accuracy,
            improvement_vs_base=hf_result.base_eval.loss - hf_result.final_eval.loss,
            steps_completed=hf_result.steps_completed,
            train_examples=hf_result.train_examples,
            validation_examples=hf_result.validation_examples,
            tokens_seen=hf_result.tokens_seen,
            trainable_parameters=hf_result.trainable_parameters,
            train_seconds=round(hf_result.train_seconds, 4),
            eval_seconds=round(hf_result.eval_seconds, 4),
        )

    # --------------------------------------------------------------- checkpoints

    def list_checkpoints(self, owner_id: str, run_id: str) -> CheckpointList:
        owner = _owner(owner_id)
        self.get_run(owner, run_id)
        items = self.store.list_checkpoints(owner, run_id)
        best = next((item.step for item in items if item.is_best), None)
        return CheckpointList(run_id=run_id, items=items, best_step=best)

    def _checkpoint_or_raise(
        self, owner: str, run_id: str, step: int | None = None
    ) -> CheckpointRecord:
        checkpoint = self.store.get_checkpoint(owner, run_id, step)
        if checkpoint is None:
            raise TrainingCheckpointNotFoundError(
                "No checkpoint found for this run"
                + (f" at step {step}" if step is not None else ""),
                run_id=run_id,
                step=step,
            )
        return checkpoint

    def _artifact_path(self, run_id: str, filename: str) -> Path:
        if not RUN_DIR_PATTERN.match(run_id):
            raise TrainingStoreError("Invalid run id in stored checkpoint")
        return self._resolve(filename)

    # ---------------------------------------------------------------------- logs

    def get_logs(self, owner_id: str, run_id: str, *, limit: int = 500, offset: int = 0) -> LogPage:
        owner = _owner(owner_id)
        self.get_run(owner, run_id)
        if limit < 1 or limit > 5000:
            raise TrainingConfigError("limit must be between 1 and 5000")
        if offset < 0:
            raise TrainingConfigError("offset must not be negative")
        items, total = self.store.list_logs(owner, run_id, limit=limit, offset=offset)
        return LogPage(run_id=run_id, items=items, total=total)

    # ----------------------------------------------------------------- comparison

    def compare_runs(self, request: ComparisonRequest) -> ComparisonResult:
        owner = _owner(request.owner_id)
        runs: list[TrainingRun] = []
        for run_id in request.run_ids:
            run = self.store.get_run(owner, run_id)
            if run is None:
                raise TrainingRunNotFoundError(
                    f"Training run '{run_id}' was not found", run_id=run_id
                )
            runs.append(run)

        rows: list[ComparisonRow] = []
        for run in runs:
            metrics = run.metrics
            rows.append(
                ComparisonRow(
                    run_id=run.run_id,
                    name=run.name,
                    base_model_id=run.base_model_id,
                    base_model_name=run.base_model_name,
                    technique=run.technique,
                    lora_rank=run.config.lora_rank,
                    lora_alpha=run.config.lora_alpha,
                    status=run.status,
                    base_val_loss=metrics.base_val_loss if metrics else None,
                    val_loss=metrics.val_loss if metrics else None,
                    val_perplexity=metrics.val_perplexity if metrics else None,
                    val_accuracy=metrics.val_accuracy if metrics else None,
                    improvement_vs_base=metrics.improvement_vs_base if metrics else None,
                    trainable_parameters=metrics.trainable_parameters if metrics else 0,
                    train_seconds=metrics.train_seconds if metrics else 0.0,
                    dataset_id=run.dataset_id,
                    dataset_sha256=run.dataset_sha256,
                )
            )

        signatures = {
            (
                run.dataset_sha256,
                run.base_model_id,
                run.config.seed,
                run.config.validation_fraction,
                run.config.max_seq_length,
            )
            for run in runs
        }
        comparable = len(signatures) == 1
        reason: str | None = None
        if not comparable:
            reason = (
                "Runs are not directly comparable: they must share the same dataset "
                "checksum, base model, seed, validation split fraction and max_seq_length."
            )
        completed = [
            row for row in rows if row.status is RunStatus.COMPLETED and row.val_loss is not None
        ]
        best_run_id: str | None = None
        if comparable and completed:
            best_run_id = min(completed, key=lambda row: row.val_loss or float("inf")).run_id
        first = runs[0]
        return ComparisonResult(
            comparable=comparable,
            reason=reason,
            dataset_id=first.dataset_id if comparable else None,
            dataset_sha256=first.dataset_sha256 if comparable else None,
            evaluation=(
                "Held-out validation split from the run's own dataset seed, scored before "
                "training with the frozen base and after training with the adapted model: "
                "token/character cross-entropy loss, perplexity and next-token accuracy. "
                "Lower loss is better; compare only runs with comparable=true."
            ),
            rows=rows,
            best_run_id=best_run_id,
        )

    # --------------------------------------------------------------------- export

    def export_adapter(
        self, owner_id: str, run_id: str, checkpoint_step: int | None = None
    ) -> AdapterExport:
        owner = _owner(owner_id)
        run = self.get_run(owner, run_id)
        if run.status is not RunStatus.COMPLETED:
            raise TrainingStateError(
                f"Run '{run_id}' is {run.status.value}; only completed runs can be exported",
                run_id=run_id,
                status=run.status.value,
            )
        dataset = self.require_dataset_rights(run)
        checkpoint = self._checkpoint_or_raise(owner, run_id, checkpoint_step)
        artifact = self._artifact_path(run_id, checkpoint.filename)
        if not artifact.exists():
            raise TrainingExportError(
                "Checkpoint artefact is missing from storage",
                run_id=run_id,
                step=checkpoint.step,
            )
        try:
            _size, digest = _digest_artifact(artifact)
        except OSError as exc:
            raise TrainingExportError(f"Unable to read checkpoint: {exc}") from exc
        if digest != checkpoint.sha256:
            raise TrainingExportError(
                "Checkpoint integrity check failed; the stored adapter was modified",
                run_id=run_id,
                step=checkpoint.step,
            )

        now = utc_now()
        exports_dir = self.root / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{run_id}-step-{checkpoint.step:05d}.zip"
        target = exports_dir / filename
        temporary = target.with_name(f"{target.name}.tmp-{uuid.uuid4().hex}")
        # An older run can outlive a catalog entry. Never silently substitute a
        # different publisher's current terms for the ones recorded at training.
        base = next(
            (
                item
                for item in load_base_models()
                if item.model_id == run.base_model_id
                and item.licence_spdx == run.base_model_licence
                and item.source_url == run.base_model_source
            ),
            None,
        )
        metadata = {
            "format": "mie-training-adapter-export-v1",
            "run_id": run.run_id,
            "run_name": run.name,
            "checkpoint_step": checkpoint.step,
            "technique": run.technique,
            "lora_rank": run.config.lora_rank,
            "lora_alpha": run.config.lora_alpha,
            "base_model": {
                "model_id": run.base_model_id,
                "display_name": run.base_model_name,
                "licence": run.base_model_licence,
                "source": run.base_model_source,
                "licence_url": base.licence_url if base else None,
                "weights_included": False,
            },
            "dataset": {
                "dataset_id": run.dataset_id,
                "name": run.dataset_name,
                "licence": run.dataset_licence,
                "source": run.dataset_source,
                "content_sha256": run.dataset_sha256,
                "rights_confirmed_at": (
                    dataset.rights_confirmed_at.isoformat() if dataset.rights_confirmed_at else None
                ),
            },
            "metrics": run.metrics.model_dump(mode="json") if run.metrics else None,
            "note": (
                "This archive excludes the base weights and training dataset. "
                "The base licence applies to the base model. Dataset terms were supplied "
                "by the uploader. Review both before publishing the adapter."
            ),
            "exported_at": now.isoformat(),
        }
        try:
            with zipfile.ZipFile(
                temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
            ) as archive:
                if run.base_model_licence == "Apache-2.0":
                    licence = Path(__file__).resolve().parents[1] / "studio/assets/LICENSE.txt"
                    archive.write(licence, "BASE-MODEL-LICENSE.txt")
                archive.writestr(
                    "metadata.json",
                    json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True),
                )
                if artifact.is_file():
                    archive.write(artifact, "adapter.json")
                else:
                    for child in sorted(item for item in artifact.rglob("*") if item.is_file()):
                        relative = child.relative_to(artifact).as_posix()
                        archive.write(child, f"adapter/{relative}")
            os.replace(temporary, target)
        except (OSError, zipfile.BadZipFile) as exc:
            temporary.unlink(missing_ok=True)
            raise TrainingExportError(f"Unable to write adapter export: {exc}") from exc

        size_bytes = target.stat().st_size
        return AdapterExport(
            run_id=run.run_id,
            checkpoint_step=checkpoint.step,
            filename=filename,
            path=str(target),
            size_bytes=size_bytes,
            sha256=_sha256_file(target),
            format="mie-lora-adapter-zip" if artifact.is_file() else "peft-adapter-zip",
            base_model_id=run.base_model_id,
            base_model_licence=run.base_model_licence,
            dataset_id=run.dataset_id,
            dataset_licence=run.dataset_licence,
            created_at=now,
        )

    # -------------------------------------------------------------------- status

    def status(self) -> TrainingStatus:
        return self.assessor.summary().model_copy(
            update={"dataset_rights_required": self.settings.enforce_release_policy}
        )

    def base_models(self) -> list[BaseModelSpec]:
        return list(load_base_models())

    def assess(self, config: TrainingConfig) -> HardwareAssessment:
        return self.assessor.assess(config)

    def evaluate_saved_tiny_adapter(
        self,
        owner_id: str,
        run_id: str,
        checkpoint_step: int | None = None,
    ) -> tuple[EvalMetrics, CheckpointRecord]:
        """Re-load a tiny adapter and re-score it on the run's validation split."""
        owner = _owner(owner_id)
        run = self.get_run(owner, run_id)
        if run.base_model_id != "mie-tiny-lm-v1":
            raise TrainingStateError("Only tiny-LoRA adapters can be re-evaluated locally")
        checkpoint = self._checkpoint_or_raise(owner, run_id, checkpoint_step)
        artifact = self._artifact_path(run_id, checkpoint.filename)
        try:
            payload = json.loads(artifact.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TrainingExportError(f"Unable to read adapter: {exc}") from exc
        try:
            load_adapter(payload)
        except ValueError as exc:
            raise TrainingExportError(f"Invalid adapter payload: {exc}") from exc
        record, parsed = self._require_valid_dataset(owner, run.dataset_id)
        _train, val_records, _dupes = split_records(
            parsed.records,
            seed=run.config.seed,
            validation_fraction=run.config.validation_fraction,
        )
        return evaluate_adapter(
            val_records, payload, max_seq_length=run.config.max_seq_length
        ), checkpoint
