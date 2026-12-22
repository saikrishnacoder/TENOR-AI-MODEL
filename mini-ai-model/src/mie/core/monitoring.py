"""Process and system resource monitoring (no third-party dependency)."""

from __future__ import annotations

import ctypes
import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

GB = 1024**3


@dataclass(frozen=True)
class ResourceSnapshot:
    """A point-in-time view of process and machine resources."""

    captured_at: datetime
    process_rss_mb: float | None
    system_ram_total_gb: float
    system_ram_available_gb: float
    data_dir_free_gb: float
    logical_cores: int


def _windows_process_rss_mb() -> float | None:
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
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return None
    return round(counters.WorkingSetSize / (1024 * 1024), 1)


def process_rss_mb() -> float | None:
    """Resident set size of this process, when the platform exposes it."""
    try:
        if os.name == "nt":
            return _windows_process_rss_mb()
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes.
        divisor = 1024 if usage > 1024 * 1024 else 1024 * 1024
        return round(usage / divisor, 1)
    except (OSError, ImportError, AttributeError):
        return None


def _memory_gb() -> tuple[float, float]:
    if os.name == "nt":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return (
                round(status.ullTotalPhys / GB, 2),
                round(status.ullAvailPhys / GB, 2),
            )
        return 0.0, 0.0

    page = os.sysconf("SC_PAGE_SIZE")
    total = page * os.sysconf("SC_PHYS_PAGES")
    available = page * os.sysconf("SC_AVPHYS_PAGES")
    return round(total / GB, 2), round(available / GB, 2)


def snapshot_resources(data_dir: Path | None = None) -> ResourceSnapshot:
    """Collect a resource snapshot; unavailable values stay ``None``."""
    total_gb, available_gb = _memory_gb()
    anchor = Path(data_dir) if data_dir is not None else Path.cwd()
    while not anchor.exists() and anchor.parent != anchor:
        anchor = anchor.parent
    free_gb = round(shutil.disk_usage(anchor).free / GB, 1)
    return ResourceSnapshot(
        captured_at=datetime.now(UTC),
        process_rss_mb=process_rss_mb(),
        system_ram_total_gb=total_gb,
        system_ram_available_gb=available_gb,
        data_dir_free_gb=free_gb,
        logical_cores=os.cpu_count() or 1,
    )
