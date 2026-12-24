"""Model identifiers reviewed for the public service, independent of editable metadata."""
from __future__ import annotations

from urllib.parse import urlsplit

from django.conf import settings

REVIEWED_MODELS = frozenset({
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-0.5b-instruct-q4_k_m",
    "qwen2.5-1.5b-instruct-q4_k_m",
})
_TRAINING_OPTIONS = frozenset({
    "epochs", "learning_rate", "batch_size", "grad_accum", "max_length",
    "lora_r", "lora_alpha", "lora_dropout", "load_in_4bit",
    "steps", "block_size", "n_layer", "n_head", "n_embd", "seed",
})
MODEL_ERROR = "Choose a reviewed Qwen2.5 0.5B or 1.5B Instruct model for this deployment."


def policy_enabled() -> bool:
    return settings.ON_VERCEL or settings.AI_ENFORCE_MODEL_POLICY


def model_allowed(model: str) -> bool:
    """Compare exact publisher or Mini identifiers, never a path or a display label."""
    return isinstance(model, str) and model in REVIEWED_MODELS


def service_errors() -> list[str]:
    """Validate hosted inference without sending prompts or exposing credentials."""
    if settings.AI_LOCAL_ONLY:
        return ["Inference runs only in Mini Studio on the model host."]
    issues = []
    if settings.AI_DEFAULT_BACKEND != "openai_compatible":
        return ["Vercel requires a remote inference service."] if settings.ON_VERCEL else []
    try:
        url = urlsplit(settings.AI_OPENAI_COMPAT_URL)
        secure = url.scheme == "https" or (
            not settings.ON_VERCEL and url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
        )
        if not secure or not url.hostname or url.username or url.password or url.query or url.fragment:
            issues.append("Configure a trusted HTTPS inference URL without credentials or query parameters.")
    except ValueError:
        issues.append("Invalid inference URL.")
    if not settings.AI_OPENAI_COMPAT_KEY.strip():
        issues.append("Configure an inference-only API key.")
    return issues


def selection_errors(backend: str | None = None, model: str | None = None) -> dict[str, str]:
    if not policy_enabled():
        return {}
    errors = {}
    configured = settings.AI_DEFAULT_BACKEND
    if configured not in {"openai_compatible", "ollama", "transformers"}:
        errors["backend"] = "Configure a supported inference backend for this deployment."
    elif backend and backend != configured:
        errors["backend"] = "Use the inference backend configured by the operator."
    if not model_allowed(model or settings.AI_DEFAULT_MODEL):
        errors["model"] = MODEL_ERROR
    return errors


def inference_unavailable() -> bool:
    return settings.AI_LOCAL_ONLY or bool(selection_errors() or (policy_enabled() and service_errors()))


def training_errors(base_model_name: str | None, hyperparameters: dict | None = None) -> dict[str, str]:
    """Only from-scratch training should pass None for the base model."""
    if not policy_enabled():
        return {}
    errors = {}
    if base_model_name is not None and not model_allowed(base_model_name):
        errors["base_model_name"] = MODEL_ERROR
    # The training worker renders each parameter as a command-line option.
    # Keep callers from injecting another model or dataset via those options.
    if hyperparameters is not None and (
        not isinstance(hyperparameters, dict)
        or any(
            key not in _TRAINING_OPTIONS or not isinstance(value, (int, float))
            for key, value in hyperparameters.items()
        )
    ):
        errors["hyperparameters"] = "Use supported numeric or boolean training options only."
    return errors
