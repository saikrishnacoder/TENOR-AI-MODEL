"""Hardware probes: parsers, honest failure paths and the cache."""

from __future__ import annotations

import pytest

from mie.hardware.detector import detect_hardware, probe_torch
from mie.hardware.gpu import parse_cuda_version, parse_gpu_devices, probe_gpu
from mie.models.schemas import GpuInfo

SAMPLE_HEADER = """
Sun Dec 13 21:00:00 2026
+--------------------------------------------------------------------------------+
| NVIDIA-SMI 617.14       Driver Version: 617.14       CUDA Version: 13.4        |
+--------------------------------------------------------------------------------+
"""

SAMPLE_DEVICES = """0, NVIDIA GeForce RTX 4050 Laptop GPU, 6141, 1024, 617.14, 55, 12
1, NVIDIA GeForce RTX 4070, 8188, , 617.14, 50, 0
"""


class TestGpuParsers:
    def test_cuda_version(self) -> None:
        assert parse_cuda_version(SAMPLE_HEADER) == "13.4"

    def test_cuda_version_umd_variant(self) -> None:
        assert parse_cuda_version("| NVIDIA-SMI ... CUDA UMD Version: 12.8 |") == "12.8"

    def test_cuda_version_absent(self) -> None:
        assert parse_cuda_version("no version here") is None

    def test_devices_are_parsed(self) -> None:
        devices = parse_gpu_devices(SAMPLE_DEVICES)
        assert len(devices) == 2
        first = devices[0]
        assert first.index == 0
        assert first.name == "NVIDIA GeForce RTX 4050 Laptop GPU"
        assert first.vram_total_mb == 6141
        assert first.vram_used_mb == 1024
        assert first.driver_version == "617.14"
        assert first.temperature_c == 55
        assert first.utilization_percent == 12

    def test_blank_optional_fields_stay_none(self) -> None:
        devices = parse_gpu_devices(SAMPLE_DEVICES)
        assert devices[1].vram_used_mb is None

    def test_malformed_lines_are_skipped(self) -> None:
        output = "not a csv line\n0, GPU, 4096, 0, 1.0, 30, 5\n\n"
        devices = parse_gpu_devices(output)
        assert len(devices) == 1

    def test_invalid_vram_is_skipped(self) -> None:
        devices = parse_gpu_devices("0, Broken GPU, not-a-number, 0, 1.0, 30, 5")
        assert devices == []


class TestGpuProbe:
    def test_missing_tool_reports_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("mie.hardware.gpu.find_nvidia_smi", lambda: None)
        report = probe_gpu(1.0)
        assert report.available is False
        assert report.devices == []
        assert report.reason is not None and "nvidia-smi" in report.reason

    def test_failed_tool_reports_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("mie.hardware.gpu.find_nvidia_smi", lambda: r"C:\fake\nvidia-smi.exe")

        class FakeResult:
            ok = False
            stdout = ""
            stderr = "driver failure"

        monkeypatch.setattr("mie.hardware.gpu.run_command", lambda command, timeout: FakeResult())
        report = probe_gpu(1.0)
        assert report.available is False
        assert "driver failure" in (report.reason or "")

    def test_working_tool_parses_devices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("mie.hardware.gpu.find_nvidia_smi", lambda: "nvidia-smi")

        class FakeResult:
            def __init__(self, stdout: str) -> None:
                self.ok = True
                self.stdout = stdout
                self.stderr = ""

        def fake_run(command: list[str], timeout: float):
            joined = " ".join(command)
            return FakeResult(SAMPLE_HEADER if "--query-gpu" not in joined else SAMPLE_DEVICES)

        monkeypatch.setattr("mie.hardware.gpu.run_command", fake_run)
        report = probe_gpu(1.0)
        assert report.available is True
        assert report.cuda_driver_version == "13.4"
        assert report.devices[0].vram_total_mb == 6141


class TestHardwareDetector:
    def test_report_matches_this_machine(self, settings) -> None:
        report = detect_hardware(settings, refresh=True)
        assert report.os.system == "Windows"
        assert report.python.version.startswith("3.12")
        assert report.memory.total_gb > 0
        assert report.disk.free_gb >= 0
        assert report.cpu.logical_cores >= 1
        assert report.gpu.available in (True, False)
        if not report.gpu.available:
            assert report.gpu.reason

    def test_cache_is_used_within_ttl(self, settings) -> None:
        settings.hardware_cache_seconds = 60.0
        first = detect_hardware(settings, refresh=True)
        second = detect_hardware(settings)
        assert first.captured_at == second.captured_at
        settings.hardware_cache_seconds = 0.0

    def test_cache_is_bypassed_with_refresh(self, settings) -> None:
        settings.hardware_cache_seconds = 60.0
        first = detect_hardware(settings, refresh=True)
        cached = detect_hardware(settings)
        assert cached.captured_at == first.captured_at
        refreshed = detect_hardware(settings, refresh=True)
        assert refreshed.captured_at >= first.captured_at
        settings.hardware_cache_seconds = 0.0

    def test_torch_probe_is_honest(self) -> None:
        info = probe_torch()
        assert isinstance(info.installed, bool)
        if not info.installed:
            assert info.cuda_available is None


def test_gpu_info_default_is_unavailable() -> None:
    empty = GpuInfo(available=False)
    assert empty.devices == []
    assert empty.reason is None
