from __future__ import annotations

from django.urls import path

from . import chat, views

app_name = "dashboard"

urlpatterns = [
    path("", views.overview, name="overview"),
    path("chat/", chat.chat, name="chat"),
    path("chat/clear/", chat.clear_chat, name="clear_chat"),
    path("runs/", views.runs, name="runs"),
    path("runs/new/", views.run_create, name="run_create"),
    path("runs/<int:run_id>/", views.run_detail, name="run_detail"),
    path("approvals/<int:approval_id>/decide/", views.approval_decide, name="approval_decide"),
    path("agents/", views.agents, name="agents"),
    path("models/", views.models, name="models"),
    path("knowledge/", views.knowledge_page, name="knowledge"),
    path("knowledge/add/", views.knowledge_add, name="knowledge_add"),
    path("memory/", views.memory_page, name="memory"),
    path("memory/prune/", views.memory_prune, name="memory_prune"),
    path("training/", views.training_page, name="training"),
    path("training/datasets/new/", views.dataset_create, name="dataset_create"),
    path("training/datasets/<int:dataset_id>/rights/", views.dataset_rights, name="dataset_rights"),
    path("training/jobs/new/", views.training_create, name="training_create"),
    path("evals/", views.eval_page, name="evals"),
    path("evals/<int:suite_id>/run/", views.eval_run, name="eval_run"),
    path("settings/", views.settings_page, name="settings"),
]
