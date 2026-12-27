from __future__ import annotations

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required, user_passes_test
from django.core.exceptions import PermissionDenied
from django.db.models import Count, Sum
from django.http import HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from apps.agents.models import Agent, Approval, Run, Step
from apps.agents.services import decide_approval, short_term_memory_for
from apps.agents.tasks import execute_run_task, resume_run_task
from apps.agents.tools import tool_enabled
from apps.core.model_policy import inference_unavailable, model_allowed, policy_enabled
from apps.evaluation.models import EvalRun, EvalSuite
from apps.evaluation.services import run_suite
from apps.knowledge import services as knowledge
from apps.knowledge.models import Document
from apps.memory.models import MemoryItem
from apps.memory.services import prune, recall
from apps.registry.models import ModelArtifact
from apps.training.models import Dataset, TrainingJob
from apps.training.services import import_jsonl, set_rights, start_job


@login_required
def overview(request: HttpRequest) -> HttpResponse:
    runs = Run.objects.all() if request.user.is_staff else Run.objects.filter(created_by=request.user)
    documents = Document.objects.all() if request.user.is_staff else Document.objects.filter(created_by=request.user)
    memories = MemoryItem.objects.all() if request.user.is_staff else MemoryItem.objects.filter(user=request.user)
    stats = {
        "total": runs.count(),
        "succeeded": runs.filter(status=Run.Status.SUCCEEDED).count(),
        "failed": runs.filter(status=Run.Status.FAILED).count(),
        "awaiting": runs.filter(status=Run.Status.AWAITING_APPROVAL).count(),
        "tokens": runs.aggregate(total=Sum("prompt_tokens") + Sum("completion_tokens"))["total"] or 0,
        "documents": documents.count(),
        "memories": memories.count(),
    }
    success_rate = round(100 * stats["succeeded"] / stats["total"]) if stats["total"] else 0
    return render(
        request,
        "dashboard/overview.html",
        {
            "stats": stats,
            "success_rate": success_rate,
            "recent_runs": runs[:8],
            "pending_approvals": Approval.objects.filter(
                status=Approval.Status.PENDING,
                **({} if request.user.is_staff else {"run__created_by": request.user}),
            )[:5],
            "models": ModelArtifact.objects.filter(is_active=True)[:4],
            "model_name": settings.AI_DEFAULT_MODEL,
            "inference_unavailable": inference_unavailable(),
            "local_only": settings.AI_LOCAL_ONLY,
            "nav": "overview",
        },
    )


@login_required
def runs(request: HttpRequest) -> HttpResponse:
    status = request.GET.get("status", "")
    queryset = Run.objects.all() if request.user.is_staff else Run.objects.filter(created_by=request.user)
    if status:
        queryset = queryset.filter(status=status)
    return render(
        request,
        "dashboard/runs.html",
        {"runs": queryset[:100], "status": status, "statuses": Run.Status.choices, "nav": "runs",
         "local_only": settings.AI_LOCAL_ONLY},
    )


@login_required
@require_POST
def run_create(request: HttpRequest) -> HttpResponse:
    if inference_unavailable():
        messages.error(request, "Hosted inference is unavailable.")
        return redirect("dashboard:overview")
    objective = request.POST.get("objective", "").strip()
    if len(objective) < 8:
        messages.error(request, "Write a clearer objective (at least 8 characters).")
        return redirect("dashboard:overview")
    run = Run.objects.create(
        objective=objective,
        backend=settings.AI_DEFAULT_BACKEND,
        model=settings.AI_DEFAULT_MODEL,
        created_by=request.user,
        max_steps=settings.AI_MAX_STEPS,
    )
    short_term_memory_for(run, user=request.user)
    run.record_event("run_created", objective=objective[:200])
    execute_run_task.delay(run.pk)
    return redirect("dashboard:run_detail", run_id=run.pk)


@login_required
def run_detail(request: HttpRequest, run_id: int) -> HttpResponse:
    runs = Run.objects.all() if request.user.is_staff else Run.objects.filter(created_by=request.user)
    run = get_object_or_404(runs, pk=run_id)
    steps = run.steps.prefetch_related("tool_calls").order_by("index")
    events = list(reversed(run.events.order_by("-id")[:200]))
    return render(
        request,
        "dashboard/run_detail.html",
        {
            "run": run,
            "steps": steps,
            "events": events,
            "last_event_id": events[-1].pk if events else 0,
            "poll_events": run.status in {
                Run.Status.QUEUED, Run.Status.PLANNING, Run.Status.RUNNING, Run.Status.AWAITING_APPROVAL,
            },
            "approvals": run.approvals.all(),
            "artifacts": run.artifacts.all(),
            "pending_approval": None if inference_unavailable() else run.approvals.filter(status=Approval.Status.PENDING).first(),
            "nav": "runs",
        },
    )


@login_required
@require_POST
def approval_decide(request: HttpRequest, approval_id: int) -> HttpResponse:
    approvals = Approval.objects.all() if request.user.is_staff else Approval.objects.filter(run__created_by=request.user)
    approval = get_object_or_404(approvals, pk=approval_id)
    if inference_unavailable():
        messages.error(request, "Hosted inference is unavailable.")
        return redirect("dashboard:run_detail", run_id=approval.run_id)
    if approval.status != Approval.Status.PENDING:
        messages.info(request, "That approval was already decided.")
        return redirect("dashboard:run_detail", run_id=approval.run_id)
    approve = request.POST.get("decision") == "approve"
    decide_approval(approval, approve=approve, decided_by=request.user, note=request.POST.get("note", ""))
    resume_run_task.delay(approval.run_id)
    messages.success(request, "Approved. The run is continuing." if approve else "Rejected. The agent will choose another approach.")
    return redirect("dashboard:run_detail", run_id=approval.run_id)


@login_required
def agents(request: HttpRequest) -> HttpResponse:
    steps = Step.objects.all() if request.user.is_staff else Step.objects.filter(run__created_by=request.user)
    return render(
        request,
        "dashboard/agents.html",
        {"agents": Agent.objects.all(), "nav": "agents", "runs_by_agent": dict(
            steps.values_list("agent_slug").annotate(total=Count("id"))
        )},
    )


@login_required
def models(request: HttpRequest) -> HttpResponse:
    catalog = list(ModelArtifact.objects.all())
    registry_candidates = set()
    if request.user.is_staff and not settings.AI_LOCAL_ONLY:
        reviewed_models_only = policy_enabled()
        registry_candidates = {
            model.slug for model in catalog
            if not model.is_default and not model.requires_license_review
            and (not reviewed_models_only or model_allowed(model.hf_repo))
        }
    return render(
        request,
        "dashboard/models.html",
        {"models": catalog, "nav": "models", "registry_candidates": registry_candidates,
         "default_model": settings.AI_DEFAULT_MODEL, "local_only": settings.AI_LOCAL_ONLY},
    )


@login_required
def knowledge_page(request: HttpRequest) -> HttpResponse:
    query = request.GET.get("q", "").strip()
    results = knowledge.search(query, top_k=6, user=request.user) if len(query) > 1 else []
    documents = Document.objects.all() if request.user.is_staff else Document.objects.filter(created_by=request.user)
    return render(
        request,
        "dashboard/knowledge.html",
        {"documents": documents[:50], "query": query, "results": results, "nav": "knowledge"},
    )


@login_required
@require_POST
def knowledge_add(request: HttpRequest) -> HttpResponse:
    title = request.POST.get("title", "").strip()
    content = request.POST.get("content", "").strip()
    if not title or len(content) < 20:
        messages.error(request, "A title and at least 20 characters of content are required.")
        return redirect("dashboard:knowledge")
    document = knowledge.ingest_document(
        title=title, content=content, source=request.POST.get("source", ""), user=request.user
    )
    messages.success(request, f"Ingested {document.chunk_count} chunks into the knowledge base.")
    return redirect("dashboard:knowledge")


@login_required
def memory_page(request: HttpRequest) -> HttpResponse:
    scope = request.GET.get("scope", "")
    queryset = MemoryItem.objects.all() if request.user.is_staff else MemoryItem.objects.filter(user=request.user)
    if scope:
        queryset = queryset.filter(scope=scope)
    query = request.GET.get("q", "").strip()
    recalled = recall(query, user=request.user) if len(query) > 1 else []
    return render(
        request,
        "dashboard/memory.html",
        {
            "items": queryset[:100],
            "scope": scope,
            "scopes": MemoryItem.Scope.choices,
            "query": query,
            "recalled": recalled,
            "nav": "memory",
        },
    )


@login_required
@require_POST
def memory_prune(request: HttpRequest) -> HttpResponse:
    deleted = prune(user=request.user)
    messages.success(request, f"Pruned {deleted} memory rows.")
    return redirect("dashboard:memory")


@login_required
def training_page(request: HttpRequest) -> HttpResponse:
    datasets = Dataset.objects.all() if request.user.is_staff else Dataset.objects.filter(created_by=request.user)
    jobs = TrainingJob.objects.select_related("dataset")
    if not request.user.is_staff:
        jobs = jobs.filter(created_by=request.user)
    validation_only = settings.AI_LOCAL_ONLY or (settings.ON_VERCEL and settings.CELERY_TASK_ALWAYS_EAGER)
    methods = TrainingJob.Method.choices
    if validation_only:
        methods = [(TrainingJob.Method.DRY_RUN.value, TrainingJob.Method.DRY_RUN.label)]
    return render(
        request,
        "dashboard/training.html",
        {"datasets": datasets, "jobs": jobs, "methods": methods, "validation_only": validation_only, "nav": "training"},
    )


@login_required
@require_POST
def dataset_create(request: HttpRequest) -> HttpResponse:
    name = request.POST.get("name", "").strip()
    if not name:
        messages.error(request, "Dataset name is required.")
        return redirect("dashboard:training")
    if len(name) > 150:
        messages.error(request, "Use a dataset name of 150 characters or fewer.")
        return redirect("dashboard:training")
    raw = request.POST.get("jsonl", "")
    upload = request.FILES.get("file")
    if upload is not None:
        try:
            raw = upload.read().decode("utf-8-sig")
        except UnicodeDecodeError:
            messages.error(request, "Upload a UTF-8 JSONL file. No dataset was created.")
            return redirect("dashboard:training")
    dataset, created = Dataset.objects.get_or_create(
        name=name, defaults={"description": request.POST.get("description", ""), "created_by": request.user},
    )
    if not created:
        messages.error(request, "That dataset name is already in use.")
        return redirect("dashboard:training")
    if raw.strip():
        report = import_jsonl(dataset, raw)
        if report.accepted:
            messages.success(request, f"Imported {report.accepted} records ({report.train} train / {report.validation} validation).")
        else:
            messages.error(request, "No valid records. The dataset remains a draft.")
    else:
        messages.info(request, "Dataset created. Paste JSONL or upload a file to add records.")
    return redirect("dashboard:training")


@login_required
@require_POST
def dataset_rights(request: HttpRequest, dataset_id: int) -> HttpResponse:
    datasets = Dataset.objects.all() if request.user.is_staff else Dataset.objects.filter(created_by=request.user)
    dataset = get_object_or_404(datasets, pk=dataset_id)
    try:
        confirmed = request.POST.get("confirmed") == "yes"
        set_rights(
            dataset, request.user, confirmed=confirmed,
            content_sha256=request.POST.get("content_sha256", ""),
            license=request.POST.get("license", ""), source=request.POST.get("source", ""),
        )
        messages.success(request, "Training permission confirmed." if confirmed else "Permission withdrawn.")
    except ValueError as exc:
        messages.error(request, str(exc))
    return redirect("dashboard:training")


@login_required
@require_POST
def training_create(request: HttpRequest) -> HttpResponse:
    datasets = Dataset.objects.all() if request.user.is_staff else Dataset.objects.filter(created_by=request.user)
    dataset = get_object_or_404(datasets, pk=request.POST.get("dataset"))
    method = request.POST.get("method", TrainingJob.Method.DRY_RUN)
    job = TrainingJob(
        name=request.POST.get("name", f"{dataset.name} {method}")[:150],
        dataset=dataset,
        method=method,
        base_model_name=request.POST.get("base_model_name", settings.AI_DEFAULT_MODEL),
        created_by=request.user,
    )
    try:
        start_job(job, launch=True)
    except ValueError as exc:
        messages.error(request, str(exc))
        return redirect("dashboard:training")
    job.refresh_from_db()
    if job.status == TrainingJob.Status.SUCCEEDED:
        messages.success(request, f"Training job finished. Metrics: {job.metrics}")
    else:
        messages.error(request, f"Training job {job.status}: {job.error or 'see job log'}")
    return redirect("dashboard:training")


def _can_access_evaluations(user) -> bool:
    if user.is_active and user.is_staff:
        return True
    raise PermissionDenied("Dashboard evaluations require a staff account.")


@login_required
@user_passes_test(_can_access_evaluations)
def eval_page(request: HttpRequest) -> HttpResponse:
    suites = EvalSuite.objects.prefetch_related("cases", "runs")
    return render(
        request,
        "dashboard/evals.html",
        {"suites": suites, "runs": EvalRun.objects.select_related("suite")[:20], "nav": "evals",
         "local_only": settings.AI_LOCAL_ONLY, "inference_unavailable": inference_unavailable()},
    )


@login_required
@user_passes_test(_can_access_evaluations)
@require_POST
def eval_run(request: HttpRequest, suite_id: int) -> HttpResponse:
    if inference_unavailable():
        messages.error(request, "Hosted inference is unavailable.")
        return redirect("dashboard:evals")
    suite = get_object_or_404(EvalSuite, pk=suite_id)
    run = run_suite(suite)
    messages.success(request, f"Evaluation finished: {run.metrics.get('passed')}/{run.metrics.get('cases')} cases passed.")
    return redirect("dashboard:evals")


@login_required
def settings_page(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "dashboard/settings.html",
        {
            "nav": "settings",
            "local_only": settings.AI_LOCAL_ONLY,
            "config": {
                "Inference backend": "Local Mini Studio only" if settings.AI_LOCAL_ONLY else settings.AI_DEFAULT_BACKEND,
                "Hosted model": "Local-only mode" if settings.AI_LOCAL_ONLY else settings.AI_DEFAULT_MODEL,
                "Embeddings": settings.AI_EMBEDDING_BACKEND,
                "Hosted inference": "Unavailable" if inference_unavailable() else "Configured",
                "Database": "PostgreSQL" if settings.DATABASE_URL else "SQLite (development)",
                "Redis": "Configured" if settings.REDIS_URL else "Disabled",
                "Agent HTTP fetch": ", ".join(settings.AI_HTTP_ALLOWLIST) if tool_enabled("http_fetch") else "Disabled",
                "Shell timeout (s)": settings.AI_SHELL_TIMEOUT,
                "Step retries": settings.AI_STEP_MAX_RETRIES,
                "Max steps per run": settings.AI_MAX_STEPS,
            },
        },
    )
