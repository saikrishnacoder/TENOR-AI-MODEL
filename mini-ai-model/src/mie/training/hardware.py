"""Base-model registry and hardware/runtime compatibility assessment.

The laboratory never estimates missing hardware. GPU facts come from MIE's
existing ``detect_hardware`` probe (``nvidia-smi`` and PyTorch); optional
runtime packages are checked with ``importlib.util.find_spec`` and never
imported just to build a compatibility report.
"""

from __future__ import annotations

import importlib.util
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from mie.config.settings import Settings
from mie.core.exceptions import (
    TrainingBaseModelNotFoundError,
    TrainingCompatibilityError,
)
from mie.hardware import detect_hardware
from mie.models.schemas import HardwareResponse
from mie.training.schemas import (
    BaseModelSpec,
    HardwareAssessment,
    TrainingConfig,
    TrainingStatus,
)

BASE_MODELS_RESOURCE = (
    Path(__file__).resolve().parents[1] / "resources" / "training" / "base_models.json"
)
HF_CORE_PACKAGES = ("torch", "transformers", "peft", "accelerate")
HF_QLORA_PACKAGES = ("bitsandbytes",)


@lru_cache
def load_base_models(path: Path | None = None) -> tuple[BaseModelSpec, ...]:
    """Load the bundled trainable-base registry (metadata only, no weights)."""
    resource = Path(path) if path is not None else BASE_MODELS_RESOURCE
    raw: dict[str, Any] = json.loads(resource.read_text(encoding="utf-8"))
    return tuple(BaseModelSpec.model_validate(item) for item in raw.get("base_models", []))


def get_base_model(model_id: str) -> BaseModelSpec:
    for spec in load_base_models():
        if spec.model_id == model_id:
            return spec
    known = ", ".join(spec.model_id for spec in load_base_models())
    raise TrainingBaseModelNotFoundError(
        f"Unknown trainable base model '{model_id}'. Known bases: {known}",
        base_model_id=model_id,
    )


def package_presence(names: tuple[str, ...]) -> dict[str, bool]:
    """Report whether optional packages are importable without importing them."""
    presence: dict[str, bool] = {}
    for name in names:
        try:
            presence[name] = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            presence[name] = False
    return presence


def estimate_vram_mb(spec: BaseModelSpec, technique: str) -> float | None:
    """Conservative VRAM estimate for an adapter run, or None for the CPU toy."""
    if spec.backend == "tiny_lora":
        return None
    params_b = spec.params_b
    if technique == "qlora":
        # 4-bit NF4 base weights plus LoRA adapters, optimizer state and activations.
        return float(math.ceil(params_b * 1024 * 0.6 + 2048))
    # bf16/fp16 frozen base plus LoRA adapters, optimizer state and activations.
    return float(math.ceil(params_b * 1024 * 2.0 + 2048))


class TrainingHardwareAssessor:
    """Assess whether a training configuration can run on this machine."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def assess(
        self,
        config: TrainingConfig,
        *,
        hardware: HardwareResponse | None = None,
        packages: dict[str, bool] | None = None,
    ) -> HardwareAssessment:
        spec = get_base_model(config.base_model_id)
        report = hardware if hardware is not None else detect_hardware(self.settings)
        present = (
            packages
            if packages is not None
            else package_presence(HF_CORE_PACKAGES + HF_QLORA_PACKAGES)
        )
        warnings: list[str] = [
            "Base model weights are frozen: only a low-rank adapter is trained, "
            "saved and exported; original weights are never modified."
        ]

        if spec.backend == "tiny_lora":
            return self._assess_tiny(config, spec, report, warnings, present)
        return self._assess_hf(config, spec, report, warnings, present)

    def _assess_tiny(
        self,
        config: TrainingConfig,
        spec: BaseModelSpec,
        report: HardwareResponse,
        warnings: list[str],
        present: dict[str, bool],
    ) -> HardwareAssessment:
        blocking: list[str] = []
        if config.technique not in spec.techniques:
            blocking.append(
                f"'{spec.model_id}' supports lora only; qlora needs a bitsandbytes CUDA "
                "base such as hf-qwen2.5-0.5b-instruct"
            )
        warnings.append(
            "CPU mode: the built-in tiny demonstrator runs pure-Python LoRA on a frozen "
            "uniform character-bigram prior. It verifies datasets, adapters, checkpoints "
            "and metrics, but it is not a language model and its scores do not measure "
            "LLM quality."
        )
        if not report.gpu.available:
            warnings.append(
                "No NVIDIA GPU detected: Hugging Face LoRA/QLoRA bases are unavailable "
                "on this machine."
            )
        safe_alternative = (
            "Use base_model_id='mie-tiny-lm-v1' with technique='lora' on CPU for a safe "
            "pipeline check, or run LoRA/QLoRA on a CUDA GPU with enough free VRAM."
        )
        if config.max_seq_length > spec.context_length:
            blocking.append(
                f"max_seq_length {config.max_seq_length} exceeds the tiny base context "
                f"of {spec.context_length}"
            )
        gpu = report.gpu.devices[0] if report.gpu.available and report.gpu.devices else None
        return HardwareAssessment(
            compatible=not blocking,
            backend=spec.backend,
            device="cpu",
            technique=config.technique,
            base_model_id=spec.model_id,
            gpu_name=gpu.name if gpu else None,
            gpu_vram_total_mb=float(gpu.vram_total_mb) if gpu else None,
            gpu_vram_free_mb=(float(gpu.vram_total_mb - (gpu.vram_used_mb or 0)) if gpu else None),
            required_vram_mb=None,
            torch_installed=bool(report.torch.installed),
            cuda_available=bool(report.torch.cuda_available),
            missing_packages=[],
            warnings=warnings,
            blocking_reasons=blocking,
            safe_alternative=safe_alternative,
        )

    def _assess_hf(
        self,
        config: TrainingConfig,
        spec: BaseModelSpec,
        report: HardwareResponse,
        warnings: list[str],
        present: dict[str, bool],
    ) -> HardwareAssessment:
        blocking: list[str] = []
        if config.technique not in spec.techniques:
            blocking.append(f"'{spec.model_id}' does not list technique '{config.technique}'")
        required = estimate_vram_mb(spec, config.technique)
        missing = [name for name in HF_CORE_PACKAGES if not present.get(name, False)]
        if config.technique == "qlora":
            missing.extend(name for name in HF_QLORA_PACKAGES if not present.get(name, False))
        if missing:
            blocking.append(
                "missing optional training packages: "
                + ", ".join(missing)
                + "; install the 'training' extra (pip install -e .[training])"
            )
        if config.max_seq_length > spec.context_length:
            blocking.append(
                f"max_seq_length {config.max_seq_length} exceeds the base context "
                f"of {spec.context_length}"
            )

        gpu = report.gpu.devices[0] if report.gpu.available and report.gpu.devices else None
        torch_installed = bool(report.torch.installed)
        cuda_available = bool(report.torch.cuda_available)
        free_mb: float | None = None
        if gpu is not None:
            free_mb = float(gpu.vram_total_mb - (gpu.vram_used_mb or 0))

        if not report.gpu.available or gpu is None:
            reason = report.gpu.reason or "no NVIDIA GPU was reported by nvidia-smi"
            blocking.append(f"CUDA GPU required: {reason}")
            warnings.append("No usable NVIDIA GPU detected; this base runs on CUDA only.")
        elif not cuda_available:
            blocking.append(
                "PyTorch does not report a working CUDA runtime"
                + ("" if torch_installed else " (torch is not installed)")
            )
        elif free_mb is not None and required is not None and free_mb < required:
            blocking.append(
                f"insufficient free GPU VRAM: {free_mb:.0f} MB free of "
                f"{gpu.vram_total_mb} MB total, but {config.technique} on "
                f"{spec.display_name} needs about {required:.0f} MB"
            )

        if (
            config.technique == "lora"
            and gpu is not None
            and required is not None
            and gpu.vram_total_mb < required
        ):
            warnings.append(
                f"{spec.display_name} LoRA needs about {required:.0f} MB; this GPU has "
                f"{gpu.vram_total_mb} MB. QLoRA may fit in less memory."
            )
        if config.technique == "qlora":
            warnings.append(
                "QLoRA uses 4-bit NF4 base weights through bitsandbytes and trains only "
                "LoRA adapters; CUDA is required."
            )

        safe_alternative = (
            "Validate the workflow safely on CPU with base_model_id='mie-tiny-lm-v1' and "
            "technique='lora'. For a real LLM adapter, free GPU memory, lower lora_rank "
            "and max_seq_length, use technique='qlora', or move to a CUDA GPU with at "
            f"least {required:.0f} MB free VRAM."
            if required is not None
            else "Validate the workflow safely on CPU with base_model_id='mie-tiny-lm-v1'."
        )
        return HardwareAssessment(
            compatible=not blocking,
            backend=spec.backend,
            device="cuda" if not blocking else "cpu",
            technique=config.technique,
            base_model_id=spec.model_id,
            gpu_name=gpu.name if gpu else None,
            gpu_vram_total_mb=float(gpu.vram_total_mb) if gpu else None,
            gpu_vram_free_mb=free_mb,
            required_vram_mb=required,
            torch_installed=torch_installed,
            cuda_available=cuda_available,
            missing_packages=missing,
            warnings=warnings,
            blocking_reasons=blocking,
            safe_alternative=safe_alternative,
        )

    def require_compatible(self, assessment: HardwareAssessment) -> None:
        if assessment.compatible:
            return
        raise TrainingCompatibilityError(
            "Training configuration is not compatible with this machine: "
            + "; ".join(assessment.blocking_reasons),
            blocking_reasons=assessment.blocking_reasons,
            warnings=assessment.warnings,
            safe_alternative=assessment.safe_alternative,
            gpu_name=assessment.gpu_name,
            gpu_vram_total_mb=assessment.gpu_vram_total_mb,
            gpu_vram_free_mb=assessment.gpu_vram_free_mb,
            required_vram_mb=assessment.required_vram_mb,
            missing_packages=assessment.missing_packages,
        )

    def summary(self, hardware: HardwareResponse | None = None) -> TrainingStatus:
        report = hardware if hardware is not None else detect_hardware(self.settings)
        presence = package_presence(HF_CORE_PACKAGES + HF_QLORA_PACKAGES)
        gpu = report.gpu.devices[0] if report.gpu.available and report.gpu.devices else None
        warnings: list[str] = []
        if gpu is None:
            warnings.append(
                "No NVIDIA GPU detected: Hugging Face LoRA/QLoRA are unavailable; "
                "the CPU tiny demonstrator remains available."
            )
        if not presence.get("torch"):
            warnings.append(
                "Optional training packages are not installed; install [training] only "
                "when you have a compatible CUDA GPU."
            )
        return TrainingStatus(
            base_models=list(load_base_models()),
            training_directory=str(self.settings.training_directory),
            optional_runtime=presence,
            hardware_summary={
                "gpu_available": report.gpu.available,
                "gpu_name": gpu.name if gpu else None,
                "gpu_vram_total_mb": gpu.vram_total_mb if gpu else None,
                "gpu_vram_used_mb": gpu.vram_used_mb if gpu else None,
                "torch_installed": report.torch.installed,
                "cuda_available": report.torch.cuda_available,
            },
            warnings=warnings,
        )


__all__ = [
    "BASE_MODELS_RESOURCE",
    "HF_CORE_PACKAGES",
    "HF_QLORA_PACKAGES",
    "TrainingHardwareAssessor",
    "estimate_vram_mb",
    "get_base_model",
    "load_base_models",
    "package_presence",
]
