from __future__ import annotations

from django.contrib import admin

from .models import ModelArtifact, ModelVersion


@admin.register(ModelArtifact)
class ModelArtifactAdmin(admin.ModelAdmin):
    list_display = ("name", "family", "params_label", "license", "backend", "is_default", "is_active")
    list_filter = ("family", "license", "backend", "is_active")
    search_fields = ("name", "hf_repo")


@admin.register(ModelVersion)
class ModelVersionAdmin(admin.ModelAdmin):
    list_display = ("artifact", "version", "status", "created_at")
    list_filter = ("status",)
