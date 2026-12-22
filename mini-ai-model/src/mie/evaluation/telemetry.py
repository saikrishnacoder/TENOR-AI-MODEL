"""Resource telemetry for evaluation runs: process RAM and GPU VRAM.

All values are observed from the operating system or the NVIDIA driver. When a
probe is unavailable the value stays ``None`` with a reason instead of being
estimated.
"""

from __future__ import annotations

import ctypes
import os
import platform
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mie.hardware.gpu import probe_gpu
from mie.hardware.system import probe_memory


def process_rss_mb() -> float | None:
    """Current process resident set size in MiB, or None if the OS call fails."""
    try:
        if sys.platform == "win32":

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(ProcessMemoryCounters)
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            handle = kernel32.GetCurrentProcess()
            ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
            if not ok:
                return None
            return counters.WorkingSetSize / (1024 * 1024)
        if sys.platform.startswith("linux"):
            status = Path("/proc/self/status").read_text(encoding="utf-8")
            for line in status.splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
            return None
        if sys.platform == "darwin":
            import resource

            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return value / (1024 * 1024)
    except Exception:  # noqa: BLE001 - telemetry is best effort
        return None
    return None


@dataclass
class ResourceSample:
    timestamp: float
    process_rss_mb: float | None = None
    system_available_mb: float | None = None
    system_total_mb: float | None = None
    gpu_available: bool = False
    gpu_name: str | None = None
    gpu_vram_used_mb: float | None = None
    gpu_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_rss_mb": self.process_rss_mb,
            "system_available_mb": self.system_available_mb,
            "system_total_mb": self.system_total_mb,
            "gpu_available": self.gpu_available,
            "gpu_name": self.gpu_name,
            "gpu_vram_used_mb": self.gpu_vram_used_mb,
            "gpu_reason": self.gpu_reason,
        }


@dataclass
class SamplingWindow:
    before: ResourceSample
    after: ResourceSample | None = None
    peak_process_rss_mb: float | None = None
    peak_gpu_vram_used_mb: float | None = None


@dataclass
class TelemetryCollector:
    """Samples process RSS and GPU VRAM before, during and after work."""

    gpu_timeout_seconds: float = 2.0
    sample_interval_seconds: float = 0.25
    enable_gpu: bool = True
    notes: list[str] = field(default_factory=list)

    def sample(self, *, include_gpu: bool = True) -> ResourceSample:
        rss = process_rss_mb()
        memory = probe_memory()
        sample = ResourceSample(
            timestamp=time.time(),
            process_rss_mb=rss,
            system_available_mb=memory.available_gb * 1024 if memory.total_gb else None,
            system_total_mb=memory.total_gb * 1024 if memory.total_gb else None,
        )
        if include_gpu and self.enable_gpu:
            gpu = probe_gpu(self.gpu_timeout_seconds)
            sample.gpu_available = gpu.available
            if gpu.available and gpu.devices:
                total_used = sum(
                    device.vram_used_mb for device in gpu.devices if device.vram_used_mb is not None
                )
                sample.gpu_vram_used_mb = float(total_used) if total_used else None
                sample.gpu_name = ", ".join(device.name for device in gpu.devices)
            else:
                sample.gpu_reason = gpu.reason
        return sample

    def open_window(self) -> SamplingWindow:
        return SamplingWindow(before=self.sample())

    def close_window(self, window: SamplingWindow) -> SamplingWindow:
        after = self.sample()
        window.after = after
        peaks_rss = [
            value
            for value in (
                window.before.process_rss_mb,
                after.process_rss_mb,
                window.peak_process_rss_mb,
            )
            if value is not None
        ]
        window.peak_process_rss_mb = max(peaks_rss) if peaks_rss else None
        peaks_vram = [
            value
            for value in (
                window.before.gpu_vram_used_mb,
                after.gpu_vram_used_mb,
                window.peak_gpu_vram_used_mb,
            )
            if value is not None
        ]
        window.peak_gpu_vram_used_mb = max(peaks_vram) if peaks_vram else None
        return window

    def monitor(self, window: SamplingWindow) -> _Monitor:
        return _Monitor(self, window)


class _Monitor:
    def __init__(self, collector: TelemetryCollector, window: SamplingWindow) -> None:
        self._collector = collector
        self._window = window
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_rss: float | None = None

    def __enter__(self) -> _Monitor:
        self._update(self._collector.sample(include_gpu=False))
        self._thread = threading.Thread(target=self._run, name="mie-eval-telemetry", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._collector.close_window(self._window)

    def _run(self) -> None:
        interval = max(0.05, self._collector.sample_interval_seconds)
        while not self._stop.wait(interval):
            rss = process_rss_mb()
            if rss is not None:
                current = self._window.peak_process_rss_mb
                self._window.peak_process_rss_mb = rss if current is None else max(current, rss)

    def _update(self, sample: ResourceSample) -> None:
        if sample.process_rss_mb is not None:
            current = self._window.peak_process_rss_mb
            self._window.peak_process_rss_mb = (
                sample.process_rss_mb if current is None else max(current, sample.process_rss_mb)
            )


def environment_snapshot() -> dict[str, Any]:
    memory = probe_memory()
    gpu = probe_gpu(2.0)
    devices = [
        {
            "name": device.name,
            "vram_total_mb": device.vram_total_mb,
            "vram_used_mb": device.vram_used_mb,
            "driver_version": device.driver_version,
        }
        for device in gpu.devices
    ]
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory_total_gb": memory.total_gb,
        "memory_available_gb": memory.available_gb,
        "gpu_available": gpu.available,
        "gpu_devices": devices,
        "gpu_reason": gpu.reason,
    }
