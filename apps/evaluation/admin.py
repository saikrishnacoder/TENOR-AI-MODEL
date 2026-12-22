from __future__ import annotations

from django.contrib import admin

from .models import EvalCase, EvalResult, EvalRun, EvalSuite, Feedback


class EvalCaseInline(admin.TabularInline):
    model = EvalCase
    extra = 0


@admin.register(EvalSuite)
class EvalSuiteAdmin(admin.ModelAdmin):
    list_display = ("name", "is_regression_gate")
    inlines = [EvalCaseInline]


@admin.register(EvalRun)
class EvalRunAdmin(admin.ModelAdmin):
    list_display = ("suite", "status", "created_at", "metrics")


@admin.register(EvalCase)
class EvalCaseAdmin(admin.ModelAdmin):
    list_display = ("suite", "name", "expect_citation")


@admin.register(EvalResult)
class EvalResultAdmin(admin.ModelAdmin):
    list_display = ("case", "passed", "latency_ms", "tokens")


@admin.register(Feedback)
class FeedbackAdmin(admin.ModelAdmin):
    list_display = ("run", "rating", "approved_for_training", "created_at")
    list_filter = ("approved_for_training", "rating")
