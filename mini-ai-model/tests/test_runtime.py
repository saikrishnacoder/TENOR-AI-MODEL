"""Runtime configuration: device selection, threading and warnings."""

from __future__ import annotations

import pytest

from mie.inference.llamacpp import build_backend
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
from mie.runtime import RuntimeConfig, runtime_status


def make_gpu(*, available: bool, total_mb: int = 6141, used_mb: int | None = 0) -> GpuInfo:
    if not available:
        return GpuInfo(available=False, reason="nvidia-smi not found")
    return GpuInfo(
        available=True,
        cuda_driver_version="13.4",
        devices=[GpuDevice(index=0, name="RTX 4050", vram_total_mb=total_mb, vram_used_mb=used_mb)],
    )


class TestDeviceSelection:
    def test_auto_picks_cuda_when_vram_allows(self) -> None:
        config = RuntimeConfig()
        device, reason = config.resolve_device(make_gpu(available=True), required_vram_mb=4000)
        assert device == "cuda"
        assert "compatible" in reason.lower()

    def test_auto_falls_back_when_vram_too_small(self) -> None:
        config = RuntimeConfig()
        device, reason = config.resolve_device(
            make_gpu(available=True, total_mb=4096, used_mb=0), required_vram_mb=8000
        )
        assert device == "cpu"
        assert "insufficient" in reason.lower()

    def test_auto_falls_back_when_gpu_missing(self) -> None:
        config = RuntimeConfig()
        device, reason = config.resolve_device(make_gpu(available=False))
        assert device == "cpu"
        assert "no nvidia gpu" in reason.lower() or "nvidia-smi" in reason.lower()

    def test_explicit_cpu_stays_cpu(self) -> None:
        config = RuntimeConfig(device="cpu")
        device, reason = config.resolve_device(make_gpu(available=True))
        assert device == "cpu"
        assert "configuration" in reason.lower()

    def test_explicit_cuda_falls_back_gracefully(self) -> None:
        config = RuntimeConfig(device="cuda")
        device, reason = config.resolve_device(make_gpu(available=False))
        assert device == "cpu"
        assert "cuda requested" in reason.lower()


class TestThreads:
    def test_default_uses_all_cores(self) -> None:
        assert RuntimeConfig().effective_threads(28) == 28

    def test_configured_threads_are_clamped(self) -> None:
        config = RuntimeConfig(n_threads=999)
        assert config.effective_threads(8) == 8

    def test_minimum_one_thread(self) -> None:
        config = RuntimeConfig(n_threads=1)
        assert config.effective_threads(28) == 1


class TestWarnings:
    def _hardware(self, gpu: GpuInfo) -> HardwareResponse:
        return HardwareResponse(
            captured_at="2026-12-13T00:00:00Z",
            os=OsInfo(system="Windows", release="", version="", machine="AMD64", hostname="h"),
            python=PythonInfo(version="3.12.14", implementation="CPython", executable="py"),
            git=GitInfo(available=False, reason="not installed"),
            cpu=CpuInfo(model="Test CPU", physical_cores=None, logical_cores=8),
            memory=MemoryInfo(total_gb=16, available_gb=8, used_percent=50),
            disk=DiskInfo(path="D:/", total_gb=100, free_gb=50, used_percent=50),
            gpu=gpu,
            torch=TorchInfo(installed=False),
        )

    def test_cuda_request_without_gpu_warns(self) -> None:
        config = RuntimeConfig(device="cuda")
        messages = config.warnings_for(self._hardware(make_gpu(available=False)))
        assert any("cuda" in message.lower() for message in messages)

    def test_sane_config_is_quiet(self) -> None:
        config = RuntimeConfig(n_ctx=4096)
        assert config.warnings_for(self._hardware(make_gpu(available=True))) == []

    def test_oversized_context_warns(self) -> None:
        config = RuntimeConfig(n_ctx=65536)
        messages = config.warnings_for(self._hardware(make_gpu(available=True)))
        assert any("kv cache" in message.lower() for message in messages)


class TestRuntimeStatus:
    def test_status_reports_truthful_phase2_state(self, settings) -> None:
        backend, _ = build_backend()
        available, _detail = backend.availability()
        payload = runtime_status(settings)
        assert payload["loaded_model"] is None
        assert payload["backend"] == backend.name
        assert payload["backend_available"] is available
        assert payload["inference_ready"] is False
        assert payload["model_state"] is None
        assert payload["device"] in ("cpu", "cuda")
        assert payload["device_reason"]
        assert payload["threads"] >= 1
        assert payload["model_dir"].endswith("models")

    def test_status_device_matches_hardware(
        self, settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("mie.hardware.gpu.find_nvidia_smi", lambda: None)
        payload = runtime_status(settings)
        assert payload["device"] == "cpu"
        assert payload["gpu_available"] is False
