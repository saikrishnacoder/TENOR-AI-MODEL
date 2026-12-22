"""NVIDIA GPU detection through ``nvidia-smi``.

The parser functions are pure so they can be tested against recorded output.
When the tool is missing or fails, the report says so; nothing is estimated.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from mie.hardware.runner import run_command
from mie.models.schemas import GpuDevice, GpuInfo

CUDA_VERSION_RE = re.compile(r"CUDA (?:UMD )?Version:\s*([0-9]+\.[0-9]+)")

NVIDIA_SMI_CANDIDATES = (
    "nvidia-smi",
    r"C:\Windows\System32\nvidia-smi.exe",
    "/usr/bin/nvidia-smi",
    "/usr/local/nvidia/bin/nvidia-smi",
)

GPU_QUERY_FIELDS = (
    "index,name,memory.total,memory.used,driver_version,temperature.gpu,utilization.gpu"
)


def parse_cuda_version(header: str) -> str | None:
    match = CUDA_VERSION_RE.search(header)
    return match.group(1) if match else None


def _to_int(value: str) -> int | None:
    try:
        return int(float(value.strip()))
    except (TypeError, ValueError):
        return None


def parse_gpu_devices(output: str) -> list[GpuDevice]:
    """Parse ``nvidia-smi --query-gpu ... --format=csv,noheader,nounits`` output."""
    devices: list[GpuDevice] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 7:
            continue
        index = _to_int(parts[0])
        vram_total = _to_int(parts[2])
        if index is None or not parts[1] or not vram_total:
            continue
        devices.append(
            GpuDevice(
                index=index,
                name=parts[1],
                vram_total_mb=vram_total,
                vram_used_mb=_to_int(parts[3]),
                driver_version=parts[4] or None,
                temperature_c=_to_int(parts[5]),
                utilization_percent=_to_int(parts[6]),
            )
        )
    return devices


def find_nvidia_smi() -> str | None:
    for candidate in NVIDIA_SMI_CANDIDATES:
        found = shutil.which(candidate) if os.sep not in candidate else candidate
        if found and Path(found).is_file():
            return found
    return None


def probe_gpu(timeout: float) -> GpuInfo:
    """Return GPU facts exactly as the driver reports them."""
    executable = find_nvidia_smi()
    if executable is None:
        return GpuInfo(
            available=False,
            reason="nvidia-smi not found; no NVIDIA driver detected on PATH",
        )

    header = run_command([executable], timeout)
    if not header.ok:
        return GpuInfo(
            available=False,
            reason=(
                f"nvidia-smi failed: {(header.stderr or header.stdout).strip() or 'unknown error'}"
            ),
        )
    cuda_version = parse_cuda_version(header.stdout)

    query = run_command(
        [
            executable,
            f"--query-gpu={GPU_QUERY_FIELDS}",
            "--format=csv,noheader,nounits",
        ],
        timeout,
    )
    if not query.ok:
        return GpuInfo(
            available=False,
            cuda_driver_version=cuda_version,
            reason=(
                f"nvidia-smi query failed: "
                f"{(query.stderr or query.stdout).strip() or 'unknown error'}"
            ),
        )

    devices = parse_gpu_devices(query.stdout)
    if not devices:
        return GpuInfo(
            available=False,
            cuda_driver_version=cuda_version,
            reason="nvidia-smi reported no GPUs",
        )
    return GpuInfo(available=True, cuda_driver_version=cuda_version, devices=devices)
