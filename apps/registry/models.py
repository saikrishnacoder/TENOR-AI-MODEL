from __future__ import annotations

from django.db import models

from apps.core.models import TimeStampedModel


class License(models.TextChoices):
    APACHE_2 = "apache-2.0", "Apache 2.0"
    MIT = "mit", "MIT"
    LLAMA_COMMUNITY = "llama3.1-community", "Llama 3.1 Community Licence"
    LLAMA_32_COMMUNITY = "llama3.2-community", "Llama 3.2 Community Licence"
    GEMMA_TERMS = "gemma-terms", "Gemma Terms of Use"
    DEEPSEEK_MODEL = "deepseek-model-licence", "DeepSeek Model Licence"
    UNKNOWN = "unknown", "Unknown - do not use commercially without review"


class ModelArtifact(TimeStampedModel):
    """An open-weight model the platform knows how to load."""

    class Backend(models.TextChoices):
        TRANSFORMERS = "transformers", "Transformers (local)"
        OLLAMA = "ollama", "Ollama"
        OPENAI_COMPATIBLE = "openai_compatible", "OpenAI-compatible (llama.cpp / vLLM)"
        SCRIPTED = "scripted", "Scripted (tests only)"

    name = models.CharField(max_length=120, unique=True)
    slug = models.SlugField(max_length=120, unique=True)
    hf_repo = models.CharField(max_length=200, blank=True, help_text="Hugging Face repository id")
    family = models.CharField(max_length=60, blank=True)
    parameter_count = models.BigIntegerField(default=0, help_text="Total parameters")
    license = models.CharField(max_length=40, choices=License.choices, default=License.UNKNOWN)
    license_url = models.URLField(blank=True)
    commercial_use = models.BooleanField(default=False)
    backend = models.CharField(max_length=32, choices=Backend.choices, default=Backend.TRANSFORMERS)
    quantization = models.CharField(max_length=40, blank=True, help_text="none, int8, q4_k_m ...")
    context_window = models.PositiveIntegerField(default=4096)
    ram_gb = models.FloatField(default=0.0, help_text="Approximate RAM/VRAM needed for CPU/GPU inference")
    notes = models.TextField(blank=True)
    is_default = models.BooleanField(default=False)
    is_active = models.BooleanField(default=True)

    class Meta:
        ordering = ("parameter_count", "name")

    def __str__(self) -> str:
        return self.name

    @property
    def requires_license_review(self) -> bool:
        """Custom terms need review even when a legacy record allows commercial use."""
        return not self.commercial_use or self.license not in (License.APACHE_2, License.MIT)

    def save(self, *args, **kwargs):
        super().save(*args, **kwargs)
        if self.is_default:
            ModelArtifact.objects.exclude(pk=self.pk).filter(is_default=True).update(is_default=False)

    @property
    def params_label(self) -> str:
        if not self.parameter_count:
            return "unknown"
        if self.parameter_count >= 1_000_000_000:
            return f"{self.parameter_count / 1_000_000_000:.1f}B"
        return f"{self.parameter_count / 1_000_000:.0f}M"


class ModelVersion(TimeStampedModel):
    """A checkpoint produced by the training pipeline or imported from the Hub."""

    class Status(models.TextChoices):
        IMPORTED = "imported", "Imported"
        TRAINING = "training", "Training"
        READY = "ready", "Ready"
        FAILED = "failed", "Failed"
        ARCHIVED = "archived", "Archived"

    artifact = models.ForeignKey(ModelArtifact, on_delete=models.CASCADE, related_name="versions")
    version = models.CharField(max_length=40)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.IMPORTED)
    checkpoint_path = models.CharField(max_length=500, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    created_by = models.ForeignKey("auth.User", null=True, blank=True, on_delete=models.SET_NULL)
    notes = models.TextField(blank=True)

    class Meta:
        unique_together = ("artifact", "version")
        ordering = ("-created_at",)

    def __str__(self) -> str:
        return f"{self.artifact.name} {self.version}"
