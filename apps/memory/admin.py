from __future__ import annotations

from django.contrib import admin

from .models import MemoryItem


@admin.register(MemoryItem)
class MemoryItemAdmin(admin.ModelAdmin):
    list_display = ("scope", "kind", "content", "importance", "created_at")
    list_filter = ("scope", "kind")
    search_fields = ("content",)
