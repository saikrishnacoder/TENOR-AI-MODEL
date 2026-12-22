from __future__ import annotations

from django.urls import include, path
from rest_framework.routers import DefaultRouter

from .views import (
    AgentViewSet, ApprovalViewSet, ArtifactViewSet, DatasetViewSet, EvalRunViewSet, EvalSuiteViewSet,
    HealthView, KnowledgeViewSet, MemoryViewSet, ModelViewSet, RunViewSet, StepViewSet,
    TrainingJobViewSet,
)

router = DefaultRouter()
router.register("runs", RunViewSet, basename="run")
router.register("approvals", ApprovalViewSet, basename="approval")
router.register("steps", StepViewSet, basename="step")
router.register("artifacts", ArtifactViewSet, basename="artifact")
router.register("knowledge", KnowledgeViewSet, basename="knowledge")
router.register("memory", MemoryViewSet, basename="memory")
router.register("models", ModelViewSet, basename="model")
router.register("datasets", DatasetViewSet, basename="dataset")
router.register("training-jobs", TrainingJobViewSet, basename="training-job")
router.register("eval-suites", EvalSuiteViewSet, basename="eval-suite")
router.register("eval-runs", EvalRunViewSet, basename="eval-run")
router.register("agents", AgentViewSet, basename="agent")

urlpatterns = [
    path("health/", HealthView.as_view(), name="health"),
    path("", include(router.urls)),
    path("auth/", include("rest_framework.urls")),
]
