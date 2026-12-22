from __future__ import annotations

from django.contrib import admin

from .models import Agent, Approval, Artifact, Run, RunEvent, Step, ToolCall


class StepInline(admin.TabularInline):
    model = Step
    extra = 0


class ApprovalInline(admin.TabularInline):
    model = Approval
    extra = 0


@admin.register(Run)
class RunAdmin(admin.ModelAdmin):
    list_display = ("id", "objective", "status", "created_by", "created_at")
    list_filter = ("status", "backend")
    search_fields = ("objective",)
    inlines = [StepInline, ApprovalInline]


@admin.register(Step)
class StepAdmin(admin.ModelAdmin):
    list_display = ("run", "index", "title", "agent_slug", "status", "retries")
    list_filter = ("status", "agent_slug")


@admin.register(ToolCall)
class ToolCallAdmin(admin.ModelAdmin):
    list_display = ("tool", "status", "duration_ms", "created_at")
    list_filter = ("tool", "status")


@admin.register(Approval)
class ApprovalAdmin(admin.ModelAdmin):
    list_display = ("run", "status", "reason", "created_at")
    list_filter = ("status",)


@admin.register(Artifact)
class ArtifactAdmin(admin.ModelAdmin):
    list_display = ("name", "run", "size", "sha256")


@admin.register(RunEvent)
class RunEventAdmin(admin.ModelAdmin):
    list_display = ("run", "event_type", "created_at")
    list_filter = ("event_type",)


@admin.register(Agent)
class AgentAdmin(admin.ModelAdmin):
    list_display = ("slug", "name", "is_active")
