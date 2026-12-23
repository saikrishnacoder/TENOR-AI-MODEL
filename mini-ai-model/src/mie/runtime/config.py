"""Runtime configuration: device choice, context and sampling defaults.

This module only describes how a load should be configured. Model lifecycle and
the active backend are owned by the model manager and inference engine, which
remain the single source of truth for what is actually loaded.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from mie.models.schemas import DeviceName, GpuInfo, HardwareResponse

ResolvedDevice = str  # "cpu" | "cuda"


class RuntimeConfig(BaseModel):
    device: DeviceName = "auto"
    n_threads: int | None = Field(default=None, ge=1)
    n_ctx: int = Field(default=4096, ge=128, le=131072)
    n_gpu_layers: int = Field(default=0, ge=-1, le=1000)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    seed: int = Field(default=-1, ge=-1)

    def effective_threads(self, logical_cores: int) -> int:
        """Configured thread count, clamped to the cores the machine has."""
        cores = max(1, logical_cores)
        if self.n_threads is None:
            return cores
        return max(1, min(self.n_threads, cores))

    def resolve_device(
        self, gpu: GpuInfo, *, required_vram_mb: int = 0
    ) -> tuple[ResolvedDevice, str]:
        """Pick the execution device and explain the choice.

        An explicit ``cuda`` request falls back to CPU when no compatible GPU
        is present; the reason string always says so.
        """
        enough_vram = gpu.available and any(
            (device.vram_total_mb - (device.vram_used_mb or 0)) >= required_vram_mb
            for device in gpu.devices
        )

        if self.device == "cpu":
            return "cpu", "CPU selected by configuration"
        if self.device == "cuda":
            if enough_vram:
                return "cuda", "CUDA selected by configuration"
            return "cpu", "CUDA requested but no GPU has enough free VRAM; using CPU"
        if enough_vram:
            return "cuda", "Automatic: compatible NVIDIA GPU detected"
        if not gpu.available:
            return "cpu", f"Automatic: {gpu.reason or 'no NVIDIA GPU detected'}"
        return "cpu", "Automatic: GPU present but VRAM is insufficient for this model"

    def warnings_for(self, hardware: HardwareResponse) -> list[str]:
        """Human-readable mismatches between the config and this machine."""
        messages: list[str] = []
        cores = hardware.cpu.logical_cores
        if self.n_threads is not None and self.n_threads > cores:
            messages.append(
                f"n_threads={self.n_threads} exceeds {cores} logical cores and will be clamped"
            )
        device, reason = self.resolve_device(hardware.gpu)
        if self.device == "cuda" and device != "cuda":
            messages.append(reason)
        if self.n_ctx > 32768:
            messages.append(f"n_ctx={self.n_ctx} needs a large KV cache; expect high RAM/VRAM use")
        return messages
