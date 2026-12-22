"""Operating system, CPU, memory, disk, Python and Git probes."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import socket
import sys
from pathlib import Path

from mie.hardware.runner import run_command
from mie.models.schemas import CpuInfo, DiskInfo, GitInfo, MemoryInfo, OsInfo, PythonInfo

GB = 1024**3


def probe_os() -> OsInfo:
    uname = platform.uname()
    return OsInfo(
        system=uname.system or platform.system() or "unknown",
        release=uname.release or "",
        version=uname.version or "",
        machine=uname.machine or "",
        hostname=socket.gethostname(),
    )


def probe_python() -> PythonInfo:
    return PythonInfo(
        version=platform.python_version(),
        implementation=platform.python_implementation(),
        executable=sys.executable,
    )


def probe_git(timeout: float) -> GitInfo:
    executable = shutil.which("git")
    if executable is None:
        return GitInfo(available=False, reason="git executable not found on PATH")
    result = run_command([executable, "--version"], timeout)
    if not result.ok:
        return GitInfo(
            available=False,
            reason=(result.stderr or result.stdout).strip() or "git --version failed",
        )
    return GitInfo(available=True, version=result.stdout.strip())


def cpu_model() -> str | None:
    system = platform.system()
    try:
        if system == "Windows":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if system == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if system == "Darwin":
            result = run_command(["sysctl", "-n", "machdep.cpu.brand_string"], 5.0)
            if result.ok and result.stdout.strip():
                return result.stdout.strip()
    except (OSError, ImportError, IndexError):
        return None
    return platform.processor().strip() or None


def probe_cpu() -> CpuInfo:
    return CpuInfo(model=cpu_model(), physical_cores=None, logical_cores=os.cpu_count() or 1)


def _windows_memory() -> tuple[float, float, float]:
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
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    total, available = status.ullTotalPhys, status.ullAvailPhys
    return total, available, round((total - available) / total * 100, 1)


def probe_memory() -> MemoryInfo:
    if platform.system() == "Windows":
        total, available, used_percent = _windows_memory()
    else:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        available = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
        used_percent = round((total - available) / total * 100, 1)
    return MemoryInfo(
        total_gb=round(total / GB, 2),
        available_gb=round(available / GB, 2),
        used_percent=used_percent,
    )


def existing_anchor(path: Path) -> Path:
    candidate = Path(path)
    while not candidate.exists() and candidate.parent != candidate:
        candidate = candidate.parent
    return candidate


def probe_disk(path: Path) -> DiskInfo:
    usage = shutil.disk_usage(existing_anchor(path))
    return DiskInfo(
        path=str(path),
        total_gb=round(usage.total / GB, 1),
        free_gb=round(usage.free / GB, 1),
        used_percent=round(usage.used / usage.total * 100, 1),
    )
