from __future__ import annotations

from django.conf import settings
from django.db import connection
from django.shortcuts import get_object_or_404
from django.utils.cache import add_never_cache_headers
from rest_framework import mixins, permissions, serializers, status, viewsets
from rest_framework.decorators import action
from rest_framework.exceptions import PermissionDenied
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.agents.models import Agent, Approval, Artifact, Run, RunEvent, Step
from apps.agents.services import decide_approval, short_term_memory_for
from apps.agents.tasks import execute_run_task, resume_run_task
from apps.core.inference import inference_readiness
from apps.core.model_policy import (
    MODEL_ERROR,
    inference_unavailable,
    model_allowed,
    policy_enabled,
)
from apps.evaluation.models import EvalRun, EvalSuite
from apps.evaluation.services import run_suite
from apps.knowledge import services as knowledge
from apps.knowledge.models import Document
from apps.memory.models import MemoryItem
from apps.memory.services import prune, recall, remember
from apps.registry.models import ModelArtifact
from apps.training.models import Dataset, TrainingJob
from apps.training.services import export_jsonl, import_jsonl, set_rights, start_job

from .serializers import (
    AgentSerializer,
    ApprovalSerializer,
    ArtifactSerializer,
    ChunkSerializer,
    DatasetImportSerializer,
    DatasetRecordSerializer,
    DatasetRightsSerializer,
    DatasetSerializer,
    DecisionSerializer,
    DocumentSerializer,
    EvalRunSerializer,
    EvalSuiteSerializer,
    FeedbackSerializer,
    MemoryCreateSerializer,
    MemorySerializer,
    ModelSerializer,
    ModelVersionSerializer,
    RunCreateSerializer,
    RunEventSerializer,
    RunSerializer,
    StepSerializer,
    TrainingJobCreateSerializer,
    TrainingJobSerializer,
)


def scripted_allowed() -> bool:
    return bool(getattr(settings, "AI_ALLOW_SCRIPTED", settings.DEBUG))


class RunViewSet(viewsets.ModelViewSet):
    queryset = Run.objects.select_related("created_by").prefetch_related("steps__tool_calls", "approvals", "artifacts")
    serializer_class = RunSerializer
    permission_classes = [IsAuthenticated]

    def _run_response(self, run, success_status):
        run.refresh_from_db()
        data = self.get_serializer(run).data
        if run.status == Run.Status.FAILED and RunEvent.objects.filter(
            run=run, event_type="run_failed", payload__code="inference_unavailable",
        ).exists():
            return Response({**data, "detail": run.error}, status=status.HTTP_503_SERVICE_UNAVAILABLE)
        return Response(data, status=success_status)

    def create(self, request, *args, **kwargs):
        payload = RunCreateSerializer(data=request.data)
        payload.is_valid(raise_exception=True)
        data = payload.validated_data
        backend = data.get("backend") or settings.AI_DEFAULT_BACKEND
        if inference_unavailable():
            return Response({"detail": "Hosted inference is unavailable."}, status=503)
        if backend == "scripted" and not scripted_allowed():
            return Response({"detail": "scripted backend is disabled"}, status=status.HTTP_400_BAD_REQUEST)
        run = Run.objects.create(
            objective=data["objective"],
            backend=backend,
            model=data.get("model") or settings.AI_DEFAULT_MODEL,
            created_by=request.user,
            max_steps=data.get("max_steps") or settings.AI_MAX_STEPS,
        )
        short_term_memory_for(run, user=request.user)
        run.record_event("run_created", objective=run.objective[:200])
        execute_run_task.delay(run.pk)
        return self._run_response(run, status.HTTP_201_CREATED)

    def get_queryset(self):
        queryset = super().get_queryset()
        if not self.request.user.is_staff:
            queryset = queryset.filter(created_by=self.request.user)
        status_filter = self.request.query_params.get("status")
        if status_filter:
            queryset = queryset.filter(status=status_filter)
        return queryset

    @action(detail=True, methods=["post"])
    def resume(self, request, pk=None):
        run = self.get_object()
        if inference_unavailable():
            return Response({"detail": "Hosted inference is unavailable."}, status=503)
        if run.status != Run.Status.AWAITING_APPROVAL:
            return Response({"detail": f"run is {run.status}, not awaiting approval"}, status=status.HTTP_409_CONFLICT)
        resume_run_task.delay(run.pk)
        return self._run_response(run, status.HTTP_200_OK)

    @action(detail=True, methods=["get"])
    def events(self, request, pk=None):
        run = self.get_object()
        events = run.events.order_by("id")
        cursor = request.query_params.get("after")
        if cursor is not None:
            after = serializers.IntegerField(min_value=0, max_value=2**63 - 1).run_validation(cursor)
            events = events.filter(pk__gt=after)
        return Response(RunEventSerializer(events[:500], many=True).data)

    @action(detail=True, methods=["get"])
    def steps(self, request, pk=None):
        run = self.get_object()
        return Response(StepSerializer(run.steps.order_by("index"), many=True).data)

    @action(detail=True, methods=["post"])
    def feedback(self, request, pk=None):
        run = self.get_object()
        serializer = FeedbackSerializer(data={**request.data, "run": run.pk})
        serializer.is_valid(raise_exception=True)
        serializer.save(created_by=request.user if request.user.is_authenticated else None)
        return Response(serializer.data, status=status.HTTP_201_CREATED)


class ApprovalViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = Approval.objects.select_related("run", "tool_call")
    serializer_class = ApprovalSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        queryset = super().get_queryset()
        return queryset if self.request.user.is_staff else queryset.filter(run__created_by=self.request.user)

    @action(detail=True, methods=["post"])
    def decide(self, request, pk=None):
        approval = self.get_object()
        if inference_unavailable():
            return Response({"detail": "Hosted inference is unavailable."}, status=503)
        if approval.status != Approval.Status.PENDING:
            return Response({"detail": "approval already decided"}, status=status.HTTP_409_CONFLICT)
        payload = DecisionSerializer(data=request.data)
        payload.is_valid(raise_exception=True)
        decide_approval(
            approval,
            approve=payload.validated_data["approve"],
            decided_by=request.user,
            note=payload.validated_data.get("note", ""),
        )
        resume_run_task.delay(approval.run_id)
        approval.refresh_from_db()
        return Response(self.get_serializer(approval).data)


class ArtifactViewSet(mixins.ListModelMixin, mixins.RetrieveModelMixin, viewsets.GenericViewSet):
    queryset = Artifact.objects.all()
    serializer_class = ArtifactSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        queryset = super().get_queryset()
        if not self.request.user.is_staff:
            queryset = queryset.filter(run__created_by=self.request.user)
        run_id = self.request.query_params.get("run")
        return queryset.filter(run_id=run_id) if run_id else queryset


class KnowledgeViewSet(viewsets.ModelViewSet):
    queryset = Document.objects.all()
    serializer_class = DocumentSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        queryset = super().get_queryset()
        return queryset if self.request.user.is_staff else queryset.filter(created_by=self.request.user)

    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        document = knowledge.ingest_document(
            title=serializer.validated_data["title"],
            content=serializer.validated_data["content"],
            source=serializer.validated_data.get("source", ""),
            metadata=serializer.validated_data.get("metadata", {}),
            user=request.user,
        )
        return Response(self.get_serializer(document).data, status=status.HTTP_201_CREATED)

    @action(detail=False, methods=["get"], permission_classes=[IsAuthenticated])
    def search(self, request):
        query = request.query_params.get("q", "").strip()
        if len(query) < 2:
            return Response({"detail": "query parameter q is required"}, status=status.HTTP_400_BAD_REQUEST)
        results = knowledge.search(query, top_k=int(request.query_params.get("top_k", 5)), user=request.user)
        return Response([
            {"document_id": r.document_id, "document_title": r.document_title, "index": r.index,
             "content": r.content, "score": r.score}
            for r in results
        ])

    @action(detail=True, methods=["get"])
    def chunks(self, request, pk=None):
        document = self.get_object()
        return Response(ChunkSerializer(document.chunks.all(), many=True).data)


class MemoryViewSet(viewsets.ModelViewSet):
    queryset = MemoryItem.objects.all()
    serializer_class = MemorySerializer
    permission_classes = [IsAuthenticated]
    http_method_names = ["get", "post", "delete", "head", "options"]

    def get_queryset(self):
        queryset = super().get_queryset()
        scope = self.request.query_params.get("scope")
        if not self.request.user.is_staff:
            queryset = queryset.filter(user=self.request.user)
        return queryset.filter(scope=scope) if scope else queryset

    def create(self, request, *args, **kwargs):
        payload = MemoryCreateSerializer(data=request.data)
        payload.is_valid(raise_exception=True)
        item = remember(**payload.validated_data, user=request.user)
        return Response(MemorySerializer(item).data, status=status.HTTP_201_CREATED)

    @action(detail=False, methods=["get"])
    def search(self, request):
        query = request.query_params.get("q", "").strip()
        results = recall(query or "*", limit=int(request.query_params.get("limit", 10)), user=request.user)
        return Response([{"content": r.content, "scope": r.scope, "kind": r.kind, "score": r.score} for r in results])

    @action(detail=False, methods=["post"])
    def prune(self, request):
        return Response({"deleted": prune(user=request.user)})


class ModelViewSet(viewsets.ModelViewSet):
    queryset = ModelArtifact.objects.all()
    serializer_class = ModelSerializer
    permission_classes = [IsAuthenticated]
    lookup_field = "slug"

    def get_permissions(self):
        permission_classes = [IsAuthenticated] if self.request.method in permissions.SAFE_METHODS else [permissions.IsAdminUser]
        return [permission() for permission in permission_classes]

    @action(detail=True, methods=["post"])
    def activate(self, request, pk=None, slug=None):
        artifact = self.get_object()
        if policy_enabled() and not model_allowed(artifact.hf_repo):
            return Response({"detail": MODEL_ERROR}, status=status.HTTP_403_FORBIDDEN)
        artifact.is_default = True
        artifact.is_active = True
        artifact.save()
        return Response(self.get_serializer(artifact).data)

    @action(detail=True, methods=["get"])
    def versions(self, request, pk=None, slug=None):
        artifact = self.get_object()
        return Response(ModelVersionSerializer(artifact.versions.all(), many=True).data)


class DatasetViewSet(viewsets.ModelViewSet):
    queryset = Dataset.objects.all()
    serializer_class = DatasetSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        queryset = super().get_queryset()
        return queryset if self.request.user.is_staff else queryset.filter(created_by=self.request.user)

    def check_object_permissions(self, request, obj):
        super().check_object_permissions(request, obj)
        if request.method in {"PATCH", "PUT", "POST", "DELETE"} and not request.user.is_staff:
            if obj.created_by_id != request.user.pk and (obj.created_by_id or policy_enabled()):
                raise PermissionDenied("Only the dataset owner or staff may change this dataset.")

    def perform_create(self, serializer):
        serializer.save(created_by=self.request.user)

    @action(detail=True, methods=["post"])
    def rights(self, request, pk=None):
        payload = DatasetRightsSerializer(data=request.data)
        payload.is_valid(raise_exception=True)
        try:
            dataset = set_rights(self.get_object(), request.user, **payload.validated_data)
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        return Response(self.get_serializer(dataset).data)

    @action(detail=True, methods=["post"])
    def import_jsonl(self, request, pk=None):
        dataset = self.get_object()
        payload = DatasetImportSerializer(data=request.data)
        payload.is_valid(raise_exception=True)
        raw = payload.validated_data.get("jsonl") or ""
        upload = request.FILES.get("file")
        if upload is not None:
            try:
                raw = upload.read().decode("utf-8-sig")
            except UnicodeDecodeError:
                return Response({"detail": "Upload a UTF-8 JSONL file. No records changed."}, status=400)
        if not raw.strip():
            return Response({"detail": "provide jsonl text or a file"}, status=status.HTTP_400_BAD_REQUEST)
        report = import_jsonl(dataset, raw, validation_ratio=payload.validated_data["validation_ratio"])
        if not report.accepted:
            return Response({"detail": "No valid records. The dataset is unchanged.",
                             "report": report.__dict__}, status=400)
        dataset.refresh_from_db()
        return Response({"report": report.__dict__, "dataset": self.get_serializer(dataset).data})

    @action(detail=True, methods=["get"])
    def records(self, request, pk=None):
        dataset = self.get_object()
        return Response(DatasetRecordSerializer(dataset.records.all()[:500], many=True).data)

    @action(detail=True, methods=["get"])
    def export(self, request, pk=None):
        dataset = self.get_object()
        if settings.ON_VERCEL:
            return Response({"detail": "File exports require a persistent worker."}, status=409)
        return Response({"train_jsonl": export_jsonl(dataset)})


class TrainingJobViewSet(viewsets.ModelViewSet):
    queryset = TrainingJob.objects.select_related("dataset", "base_model")
    serializer_class = TrainingJobSerializer
    permission_classes = [IsAuthenticated]
    http_method_names = ["get", "post", "head", "options"]

    def get_queryset(self):
        queryset = super().get_queryset()
        return queryset if self.request.user.is_staff else queryset.filter(created_by=self.request.user)

    def create(self, request, *args, **kwargs):
        payload = TrainingJobCreateSerializer(data=request.data)
        payload.is_valid(raise_exception=True)
        data = payload.validated_data
        datasets = Dataset.objects.all() if request.user.is_staff else Dataset.objects.filter(created_by=request.user)
        dataset = get_object_or_404(datasets, pk=data["dataset"])
        job = TrainingJob(
            name=data["name"],
            dataset=dataset,
            method=data["method"],
            base_model_name=data.get("base_model_name") or settings.AI_DEFAULT_MODEL,
            base_model=ModelArtifact.objects.filter(hf_repo=data.get("base_model_name")).first(),
            hyperparameters=data.get("hyperparameters") or {},
            created_by=request.user,
        )
        try:
            start_job(job, launch=data["launch"])
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        job.refresh_from_db()
        return Response(self.get_serializer(job).data, status=status.HTTP_201_CREATED)


class EvalSuiteViewSet(viewsets.ModelViewSet):
    queryset = EvalSuite.objects.prefetch_related("cases")
    serializer_class = EvalSuiteSerializer
    permission_classes = [permissions.IsAdminUser]

    @action(detail=True, methods=["post"])
    def run(self, request, pk=None):
        suite = self.get_object()
        if inference_unavailable():
            return Response({"detail": "Hosted inference is unavailable."}, status=503)
        eval_run = run_suite(suite)
        return Response(EvalRunSerializer(eval_run).data, status=status.HTTP_201_CREATED)

    @action(detail=True, methods=["get"])
    def runs(self, request, pk=None):
        suite = self.get_object()
        return Response(EvalRunSerializer(suite.runs.all()[:20], many=True).data)


class EvalRunViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = EvalRun.objects.select_related("suite").prefetch_related("results")
    serializer_class = EvalRunSerializer
    permission_classes = [permissions.IsAdminUser]


class AgentViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = Agent.objects.filter(is_active=True)
    serializer_class = AgentSerializer
    permission_classes = [IsAuthenticated]


class StepViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = Step.objects.prefetch_related("tool_calls")
    serializer_class = StepSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        queryset = super().get_queryset()
        if not self.request.user.is_staff:
            queryset = queryset.filter(run__created_by=self.request.user)
        run_id = self.request.query_params.get("run")
        return queryset.filter(run_id=run_id) if run_id else queryset


class HealthView(APIView):
    permission_classes = [AllowAny]

    def get(self, request):
        db_ok = True
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                cursor.fetchone()
        except Exception:  # noqa: BLE001
            db_ok = False
        readiness = inference_readiness()
        configured = readiness not in {"local_only", "unconfigured"}
        healthy = db_ok and readiness in {"ready", "local_only", "not_checked"}
        response = Response({
            "status": "ok" if healthy else "degraded",
            "local_only": settings.AI_LOCAL_ONLY,
            "inference_configured": configured,
            "inference_ready": True if readiness == "ready" else False if readiness == "unavailable" else None,
            "inference_status": readiness,
            "model_policy_enforced": policy_enabled(),
            "database": "ok" if db_ok else "unreachable",
            "backend": settings.AI_DEFAULT_BACKEND,
            "model": settings.AI_DEFAULT_MODEL,
            "redis": bool(settings.REDIS_URL),
            "celery_eager": settings.CELERY_TASK_ALWAYS_EAGER,
        }, status=status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE)
        add_never_cache_headers(response)
        return response
