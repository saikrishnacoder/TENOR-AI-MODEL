"""Training engine tests: planning, LoRA, compatibility, checkpoints and export."""

from __future__ import annotations

import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mie.config.settings import Settings
from mie.core.exceptions import (
    TrainingCheckpointNotFoundError,
    TrainingCompatibilityError,
    TrainingExecutionError,
    TrainingExportError,
    TrainingRunNotFoundError,
    TrainingStateError,
)
from mie.models.schemas import (
    CpuInfo,
    DiskInfo,
    GitInfo,
    GpuDevice,
    GpuInfo,
    HardwareResponse,
    MemoryInfo,
    OsInfo,
    PythonInfo,
    TorchInfo,
)
from mie.training import (
    ComparisonRequest,
    RunCreateRequest,
    RunStatus,
    TrainingConfig,
    TrainingHardwareAssessor,
    TrainingManager,
)
from mie.training.tiny_lora import load_adapter

OWNER = "alice"
OTHER = "bob"
SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "training" / "support_tickets.jsonl"


def _manager(settings: Settings) -> TrainingManager:
    return TrainingManager(settings)


def _register(manager: TrainingManager):
    return manager.register_dataset(
        OWNER,
        name="Support tickets",
        filename=SAMPLE.name,
        content=SAMPLE.read_bytes(),
        licence="MIT",
        source="MIE examples/training/support_tickets.jsonl",
    )


def _tiny_config(**overrides) -> TrainingConfig:
    defaults = dict(
        base_model_id="mie-tiny-lm-v1",
        technique="lora",
        lora_rank=2,
        lora_alpha=8.0,
        learning_rate=0.5,
        epochs=4,
        batch_size=8,
        max_seq_length=128,
        max_steps=40,
        checkpoint_every=20,
        seed=42,
    )
    defaults.update(overrides)
    return TrainingConfig(**defaults)


def _create_run(manager: TrainingManager, dataset_id: str, config: TrainingConfig, name="Tiny"):
    return manager.create_run(
        RunCreateRequest(owner_id=OWNER, name=name, dataset_id=dataset_id, config=config)
    )


def _hardware(gpu: GpuInfo, *, torch_installed: bool = True, cuda: bool = True) -> HardwareResponse:
    return HardwareResponse(
        captured_at=datetime(2026, 12, 21, tzinfo=UTC),
        os=OsInfo(system="Windows", release="", version="", machine="AMD64", hostname="h"),
        python=PythonInfo(version="3.12.10", implementation="CPython", executable="py"),
        git=GitInfo(available=False, reason="not installed"),
        cpu=CpuInfo(model="Test CPU", physical_cores=None, logical_cores=8),
        memory=MemoryInfo(total_gb=16, available_gb=8, used_percent=50),
        disk=DiskInfo(path="D:/", total_gb=100, free_gb=50, used_percent=50),
        gpu=gpu,
        torch=TorchInfo(
            installed=torch_installed, cuda_available=cuda if torch_installed else None
        ),
    )


def test_planned_run_does_not_train_until_started(settings: Settings) -> None:
    manager = _manager(settings)
    dataset = _register(manager)
    planned = _create_run(manager, dataset.dataset_id, _tiny_config())

    assert planned.status is RunStatus.PLANNED
    assert planned.metrics is None
    assert planned.started_at is None
    assert planned.dataset_licence == "MIT"
    assert planned.base_model_licence == "Apache-2.0"
    assert planned.hardware.compatible is True
    assert planned.hardware.device == "cpu"
    assert any("not a language model" in warning for warning in planned.hardware.warnings)
    assert not (settings.training_directory / "runs" / planned.run_id).exists()
    planned_logs = manager.get_logs(OWNER, planned.run_id)
    assert any("No training has started" in entry.message for entry in planned_logs.items)

    finished = manager.start_run(OWNER, planned.run_id)
    assert finished.status is RunStatus.COMPLETED
    assert finished.started_at is not None
    assert finished.finished_at is not None
    assert finished.progress.percent == 100.0
    assert finished.progress.current_step == 40
    assert finished.progress.total_steps == 40
    metrics = finished.metrics
    assert metrics is not None
    assert metrics.base_val_loss == pytest.approx(4.585, abs=0.01)
    assert metrics.val_loss is not None
    assert metrics.val_loss < metrics.base_val_loss
    assert metrics.improvement_vs_base == pytest.approx(metrics.base_val_loss - metrics.val_loss)
    assert metrics.val_perplexity == pytest.approx(2.718281828**metrics.val_loss, rel=1e-6)
    assert 0.0 <= metrics.val_accuracy <= 1.0
    assert metrics.steps_completed == 40
    assert metrics.train_examples == 6
    assert metrics.validation_examples == 2
    assert metrics.tokens_seen > 0
    assert metrics.trainable_parameters == 2 * 98 * 2
    assert metrics.train_seconds >= 0.0
    assert finished.adapter_path is not None
    assert (settings.training_directory / finished.adapter_path).is_file()

    checkpoints = manager.list_checkpoints(OWNER, finished.run_id)
    assert [item.step for item in checkpoints.items] == [20, 40]
    assert checkpoints.best_step in {20, 40}
    assert sum(1 for item in checkpoints.items if item.is_best) == 1
    for item in checkpoints.items:
        path = settings.training_directory / item.filename
        assert path.is_file()
        assert path.stat().st_size == item.size_bytes

    logs = manager.get_logs(OWNER, finished.run_id)
    messages = [entry.message for entry in logs.items]
    assert any("Split: 6 train / 2 validation" in message for message in messages)
    assert any("Base validation (uniform prior)" in message for message in messages)
    assert any("Run completed" in message for message in messages)

    with pytest.raises(TrainingRunNotFoundError):
        manager.get_run(OTHER, finished.run_id)


def test_insufficient_hardware_is_explained_and_not_started(settings: Settings) -> None:
    manager = _manager(settings)
    dataset = _register(manager)

    qlora = _create_run(
        manager,
        dataset.dataset_id,
        TrainingConfig(
            base_model_id="hf-qwen2.5-0.5b-instruct",
            technique="qlora",
            epochs=1,
            max_steps=2,
            max_seq_length=64,
        ),
        name="QLoRA request",
    )
    assert qlora.status is RunStatus.PLANNED
    assert qlora.hardware.compatible is False
    assert qlora.hardware.missing_packages
    assert "torch" in qlora.hardware.missing_packages
    assert qlora.hardware.required_vram_mb == pytest.approx(2356, abs=1)
    assert any(
        "missing optional training packages" in reason for reason in qlora.hardware.blocking_reasons
    )
    assert "mie-tiny-lm-v1" in qlora.hardware.safe_alternative
    assert qlora.hardware.safe_alternative.endswith("2356 MB free VRAM.")

    with pytest.raises(TrainingCompatibilityError) as excinfo:
        manager.start_run(OWNER, qlora.run_id)
    error = excinfo.value
    assert error.http_status == 409
    assert error.details["required_vram_mb"] == pytest.approx(2356, abs=1)
    assert "mie-tiny-lm-v1" in error.details["safe_alternative"]
    assert "missing optional training packages" in str(error)
    still_planned = manager.get_run(OWNER, qlora.run_id)
    assert still_planned.status is RunStatus.PLANNED
    assert not (settings.training_directory / "runs" / qlora.run_id).exists()

    tiny_qlora = _create_run(
        manager,
        dataset.dataset_id,
        _tiny_config(technique="qlora", max_steps=2),
        name="QLoRA on tiny",
    )
    assert tiny_qlora.hardware.compatible is False
    assert any("supports lora only" in reason for reason in tiny_qlora.hardware.blocking_reasons)
    with pytest.raises(TrainingCompatibilityError, match="supports lora only"):
        manager.start_run(OWNER, tiny_qlora.run_id)


def test_hardware_assessor_checks_free_vram_for_cuda(settings: Settings) -> None:
    assessor = TrainingHardwareAssessor(settings)
    packages = {
        "torch": True,
        "transformers": True,
        "peft": True,
        "accelerate": True,
        "bitsandbytes": True,
    }
    config = TrainingConfig(
        base_model_id="hf-qwen2.5-0.5b-instruct",
        technique="qlora",
        max_seq_length=64,
        max_steps=2,
        epochs=1,
    )

    too_small = _hardware(
        GpuInfo(
            available=True,
            devices=[
                GpuDevice(index=0, name="Test GPU 4GB", vram_total_mb=4096, vram_used_mb=3096)
            ],
        )
    )
    blocked = assessor.assess(config, hardware=too_small, packages=packages)
    assert blocked.compatible is False
    assert blocked.gpu_vram_total_mb == 4096
    assert blocked.gpu_vram_free_mb == 1000
    assert blocked.required_vram_mb == pytest.approx(2356, abs=1)
    assert any(
        "insufficient free GPU VRAM: 1000 MB free" in reason for reason in blocked.blocking_reasons
    )
    assert "2356 MB" in blocked.safe_alternative

    enough = _hardware(
        GpuInfo(
            available=True,
            devices=[
                GpuDevice(index=0, name="Test GPU 8GB", vram_total_mb=8192, vram_used_mb=1024)
            ],
        )
    )
    allowed = assessor.assess(config, hardware=enough, packages=packages)
    assert allowed.compatible is True
    assert allowed.device == "cuda"
    assert allowed.missing_packages == []
    assert allowed.required_vram_mb == pytest.approx(2356, abs=1)
    assert any("4-bit NF4" in warning for warning in allowed.warnings)

    no_packages = assessor.assess(config, hardware=enough, packages={})
    assert no_packages.compatible is False
    assert no_packages.missing_packages == [
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "bitsandbytes",
    ]


def test_checkpoint_export_reload_and_integrity(settings: Settings) -> None:
    manager = _manager(settings)
    dataset = _register(manager)
    run = _create_run(manager, dataset.dataset_id, _tiny_config())
    finished = manager.start_run(OWNER, run.run_id)
    assert finished.metrics is not None
    checkpoints = manager.list_checkpoints(OWNER, finished.run_id)
    best = next(item for item in checkpoints.items if item.is_best)

    reloaded_eval, reloaded_checkpoint = manager.evaluate_saved_tiny_adapter(OWNER, finished.run_id)
    assert reloaded_checkpoint.step == best.step
    assert reloaded_eval.loss == pytest.approx(best.val_loss, rel=1e-9)
    assert reloaded_eval.perplexity == pytest.approx(best.val_perplexity, rel=1e-9)

    export = manager.export_adapter(OWNER, finished.run_id, checkpoint_step=best.step)
    export_path = Path(export.path)
    assert export_path.is_file()
    assert export.filename == f"{finished.run_id}-step-{best.step:05d}.zip"
    assert export.size_bytes == export_path.stat().st_size
    assert export.base_model_licence == "Apache-2.0"
    assert export.dataset_licence == "MIT"
    assert export.format == "mie-lora-adapter-zip"
    with zipfile.ZipFile(export_path) as archive:
        assert set(archive.namelist()) == {
            "BASE-MODEL-LICENSE.txt",
            "adapter.json",
            "metadata.json",
        }
        assert b"END OF TERMS AND CONDITIONS" in archive.read("BASE-MODEL-LICENSE.txt")
        metadata = json.loads(archive.read("metadata.json"))
        adapter = json.loads(archive.read("adapter.json"))
    assert metadata["base_model"]["weights_included"] is False
    assert metadata["base_model"]["licence"] == "Apache-2.0"
    assert metadata["base_model"]["licence_url"] == "https://www.apache.org/licenses/LICENSE-2.0"
    assert metadata["dataset"]["licence"] == "MIT"
    assert metadata["checkpoint_step"] == best.step
    assert adapter["format"] == "mie-lora-adapter-v1"
    assert adapter["base_model_id"] == "mie-tiny-lm-v1"
    load_adapter(adapter)

    checkpoint_path = settings.training_directory / best.filename
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    payload["weights"]["B"][0][0] = 123.0
    checkpoint_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(TrainingExportError, match="integrity check failed"):
        manager.export_adapter(OWNER, finished.run_id, checkpoint_step=best.step)

    with pytest.raises(TrainingCheckpointNotFoundError):
        manager.export_adapter(OWNER, finished.run_id, checkpoint_step=999)
    with pytest.raises(TrainingRunNotFoundError):
        manager.export_adapter(OTHER, finished.run_id)


def test_compare_requires_identical_evaluation_setup(settings: Settings) -> None:
    manager = _manager(settings)
    dataset = _register(manager)
    first = manager.start_run(
        OWNER,
        _create_run(
            manager,
            dataset.dataset_id,
            _tiny_config(lora_rank=1, max_steps=30, checkpoint_every=15),
            "r1",
        ).run_id,
    )
    second = manager.start_run(
        OWNER,
        _create_run(
            manager,
            dataset.dataset_id,
            _tiny_config(lora_rank=4, max_steps=30, checkpoint_every=15),
            "r4",
        ).run_id,
    )
    other_seed = manager.start_run(
        OWNER,
        _create_run(
            manager,
            dataset.dataset_id,
            _tiny_config(lora_rank=2, seed=7, max_steps=30, checkpoint_every=15),
            "seed7",
        ).run_id,
    )

    comparison = manager.compare_runs(
        ComparisonRequest(owner_id=OWNER, run_ids=[first.run_id, second.run_id])
    )
    assert comparison.comparable is True
    assert comparison.reason is None
    assert comparison.dataset_sha256 == dataset.content_sha256
    assert len(comparison.rows) == 2
    completed = [row for row in comparison.rows if row.status is RunStatus.COMPLETED]
    assert len(completed) == 2
    assert all(row.val_loss is not None and row.improvement_vs_base > 0 for row in completed)
    assert comparison.best_run_id == min(completed, key=lambda row: row.val_loss or 0.0).run_id
    assert "validation" in comparison.evaluation.lower()

    mismatched = manager.compare_runs(
        ComparisonRequest(owner_id=OWNER, run_ids=[first.run_id, other_seed.run_id])
    )
    assert mismatched.comparable is False
    assert mismatched.best_run_id is None
    assert "not directly comparable" in (mismatched.reason or "")
    assert mismatched.dataset_id is None

    with pytest.raises(TrainingRunNotFoundError):
        manager.compare_runs(ComparisonRequest(owner_id=OTHER, run_ids=[first.run_id]))


def test_owner_isolation_for_runs_logs_and_checkpoints(settings: Settings) -> None:
    manager = _manager(settings)
    dataset = _register(manager)
    finished = manager.start_run(
        OWNER,
        _create_run(
            manager, dataset.dataset_id, _tiny_config(max_steps=10, checkpoint_every=5)
        ).run_id,
    )
    assert manager.list_runs(OTHER).total == 0
    with pytest.raises(TrainingRunNotFoundError):
        manager.get_run(OTHER, finished.run_id)
    with pytest.raises(TrainingRunNotFoundError):
        manager.list_checkpoints(OTHER, finished.run_id)
    with pytest.raises(TrainingRunNotFoundError):
        manager.get_logs(OTHER, finished.run_id)
    with pytest.raises(TrainingRunNotFoundError):
        manager.export_adapter(OTHER, finished.run_id)


def test_execution_failure_marks_run_failed(settings: Settings, monkeypatch) -> None:
    manager = _manager(settings)
    dataset = _register(manager)
    run = _create_run(manager, dataset.dataset_id, _tiny_config(max_steps=5, checkpoint_every=5))

    def boom(*args, **kwargs):
        raise RuntimeError("simulated trainer failure")

    monkeypatch.setattr("mie.training.manager.train_tiny_lora", boom)
    with pytest.raises(TrainingExecutionError, match="simulated trainer failure"):
        manager.start_run(OWNER, run.run_id)
    failed = manager.get_run(OWNER, run.run_id)
    assert failed.status is RunStatus.FAILED
    assert failed.finished_at is not None
    assert "Tiny LoRA training failed: simulated trainer failure" in (failed.error or "")
    assert any(
        entry.level == "ERROR" and "Run failed" in entry.message
        for entry in manager.get_logs(OWNER, run.run_id).items
    )


def test_repeated_start_is_rejected(settings: Settings) -> None:
    manager = _manager(settings)
    dataset = _register(manager)
    run = _create_run(manager, dataset.dataset_id, _tiny_config(max_steps=5, checkpoint_every=5))
    manager.start_run(OWNER, run.run_id)
    with pytest.raises(TrainingStateError, match="only a planned run can be started"):
        manager.start_run(OWNER, run.run_id)


def test_status_lists_bases_and_optional_runtime(settings: Settings) -> None:
    manager = _manager(settings)
    status = manager.status()
    assert {item.model_id for item in status.base_models} == {
        "mie-tiny-lm-v1",
        "hf-qwen2.5-0.5b-instruct",
        "hf-qwen2.5-1.5b-instruct",
    }
    assert set(status.optional_runtime) == {
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "bitsandbytes",
    }
    assert status.training_directory == str(settings.training_directory)
    assert "gpu_available" in status.hardware_summary
    assert all(item.licence_spdx for item in status.base_models)
