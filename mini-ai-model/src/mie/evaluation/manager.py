"""EvaluationManager: run benchmarks, reports, comparison, regression and export.

Model, RAG, context and tool items execute through MIE's real subsystems. Every
generation failure becomes a recorded item error (or a failed run when the model
cannot be prepared); no score is synthesized when a response is missing.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
import uuid
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Any

from mie.config.settings import Settings
from mie.context.conversation import ConversationManager, engine_generator
from mie.context.session_manager import SessionManager
from mie.core.exceptions import (
    EvaluationDatasetError,
    EvaluationDatasetNotFoundError,
    EvaluationError,
    EvaluationItemNotFoundError,
    EvaluationModelUnavailableError,
    EvaluationRunNotFoundError,
    EvaluationStateError,
    MieError,
)
from mie.evaluation import metrics as scoring
from mie.evaluation import reporting
from mie.evaluation.datasets import (
    CORPUS_DIR,
    canonical_dataset_sha256,
    dataset_summary,
    load_builtin_datasets,
    resolve_corpus_files,
)
from mie.evaluation.schemas import (
    MODEL_CATEGORIES,
    BenchmarkReport,
    DatasetRef,
    DatasetRegistrationRequest,
    DatasetSummary,
    EvaluationDataset,
    EvaluationItem,
    EvaluationRun,
    EvaluationRunRequest,
    EvaluationRunSettings,
    EvaluationStatus,
    ExportResult,
    HumanEvaluation,
    HumanEvaluationRequest,
    ItemResult,
    RegressionReport,
    RunComparison,
    utc_now,
    validate_owner_id,
)
from mie.evaluation.store import SQLiteEvaluationStore
from mie.evaluation.telemetry import (
    TelemetryCollector,
    environment_snapshot,
)
from mie.inference.types import GenerationOptions
from mie.knowledge import KnowledgeManager
from mie.models.catalog import load_catalog
from mie.tools import ToolManager

logger = logging.getLogger("mie.evaluation.manager")

EVAL_OWNER = "mie_evaluation"


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class EvaluationManager:
    def __init__(
        self,
        settings: Settings,
        *,
        engine: Any = None,
        model_manager: Any = None,
        telemetry: TelemetryCollector | None = None,
        store: SQLiteEvaluationStore | None = None,
    ) -> None:
        self.settings = settings
        self.settings.ensure_directories()
        self.engine = engine
        self.model_manager = model_manager
        self.telemetry = telemetry or TelemetryCollector()
        self.store = store or SQLiteEvaluationStore(settings.evaluation_database_path)
        self._builtin_datasets: dict[str, EvaluationDataset] | None = None

    # ------------------------------------------------------------------ datasets
    @property
    def builtin_datasets(self) -> dict[str, EvaluationDataset]:
        if self._builtin_datasets is None:
            self._builtin_datasets = load_builtin_datasets()
        return self._builtin_datasets

    def default_dataset_ids(self) -> list[str]:
        return sorted(self.builtin_datasets)

    def default_model_id(self) -> str:
        if self.model_manager is not None:
            try:
                recommended = self.model_manager.catalog.recommended()
                if recommended:
                    return recommended[0].model_id
            except Exception:  # noqa: BLE001 - fall back to the bundled catalog
                pass
        recommended = load_catalog().recommended()
        if recommended:
            return recommended[0].model_id
        return load_catalog().models[0].model_id

    def list_datasets(self, owner_id: str | None = None) -> list[DatasetSummary]:
        datasets = [dataset_summary(dataset) for dataset in self.builtin_datasets.values()]
        if owner_id is not None:
            owner = validate_owner_id(owner_id)
            datasets.extend(
                dataset_summary(dataset) for dataset in self.store.list_custom_datasets(owner)
            )
        return datasets

    def get_dataset(self, owner_id: str, dataset_id: str) -> EvaluationDataset:
        owner = validate_owner_id(owner_id)
        custom = self.store.get_custom_dataset(owner, dataset_id)
        if custom is not None:
            return custom
        builtin = self.builtin_datasets.get(dataset_id)
        if builtin is None:
            raise EvaluationDatasetNotFoundError(
                f"evaluation dataset not found: {dataset_id}", dataset_id=dataset_id
            )
        return builtin

    def _resolve_dataset(self, owner_id: str, dataset_id: str) -> EvaluationDataset:
        return self.get_dataset(owner_id, dataset_id)

    def register_dataset(self, request: DatasetRegistrationRequest) -> DatasetSummary:
        owner = validate_owner_id(request.owner_id)
        dataset_id = request.dataset_id.strip()
        if not dataset_id:
            raise EvaluationDatasetError("dataset_id must not be empty")
        if dataset_id in self.builtin_datasets:
            raise EvaluationDatasetError(
                f"dataset_id {dataset_id!r} is reserved for a built-in dataset"
            )
        if len(request.items) > self.settings.evaluation_max_dataset_items:
            raise EvaluationDatasetError(
                f"dataset has {len(request.items)} items; limit is "
                f"{self.settings.evaluation_max_dataset_items}"
            )
        dataset = EvaluationDataset(
            dataset_id=dataset_id,
            name=request.name.strip() or dataset_id,
            version=request.version.strip() or "1.0.0",
            description=request.description.strip(),
            licence=request.licence.strip() or "unspecified",
            source=request.source.strip() or "user-supplied",
            items=request.items,
            owner_id=owner,
            builtin=False,
        )
        payload_bytes = len(json.dumps(dataset.model_dump(mode="json")).encode("utf-8"))
        if payload_bytes > self.settings.evaluation_max_dataset_bytes:
            raise EvaluationDatasetError(
                f"dataset payload is {payload_bytes} bytes; limit is "
                f"{self.settings.evaluation_max_dataset_bytes}"
            )
        dataset.sha256 = canonical_dataset_sha256(dataset)
        self.store.save_dataset(owner, dataset)
        return dataset_summary(dataset)

    # --------------------------------------------------------------------- runs
    def create_run(self, request: EvaluationRunRequest) -> EvaluationRun:
        owner = validate_owner_id(request.owner_id)
        dataset_ids = request.dataset_ids or self.default_dataset_ids()
        datasets = [self._resolve_dataset(owner, dataset_id) for dataset_id in dataset_ids]
        if not datasets:
            raise EvaluationDatasetError("no evaluation datasets are available")
        refs = [
            DatasetRef(
                dataset_id=dataset.dataset_id,
                name=dataset.name,
                version=dataset.version,
                sha256=dataset.sha256 or canonical_dataset_sha256(dataset),
                item_count=len(dataset.items),
                licence=dataset.licence,
                source=dataset.source,
            )
            for dataset in datasets
        ]
        run_settings = EvaluationRunSettings(
            max_tokens=(
                request.max_tokens
                if request.max_tokens is not None
                else self.settings.evaluation_default_max_tokens
            ),
            temperature=(
                request.temperature
                if request.temperature is not None
                else self.settings.evaluation_default_temperature
            ),
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            seed=(
                request.seed if request.seed is not None else self.settings.evaluation_default_seed
            ),
            rag_top_k=request.rag_top_k,
            load_model=request.load_model,
            max_context_tokens=request.max_context_tokens,
        )
        run = EvaluationRun(
            run_id=f"eval_{uuid.uuid4().hex[:16]}",
            owner_id=owner,
            status="planned",
            requested_model_id=request.model_id,
            datasets=refs,
            settings=run_settings,
            notes=request.notes,
            item_count=sum(ref.item_count for ref in refs),
        )
        self.store.save_run(run)
        logger.info(
            "evaluation.run.created run=%s owner=%s datasets=%s items=%s",
            run.run_id,
            owner,
            [ref.dataset_id for ref in refs],
            run.item_count,
        )
        return run

    def get_run(self, owner_id: str, run_id: str) -> EvaluationRun:
        owner = validate_owner_id(owner_id)
        run = self.store.get_run(owner, run_id)
        if run is None:
            raise EvaluationRunNotFoundError(f"evaluation run not found: {run_id}", run_id=run_id)
        return run

    def list_runs(self, owner_id: str, limit: int = 100) -> list[EvaluationRun]:
        owner = validate_owner_id(owner_id)
        return self.store.list_runs(owner, limit=limit)

    def queue_run(self, owner_id: str, run_id: str) -> EvaluationRun:
        run = self.get_run(owner_id, run_id)
        if run.status not in ("planned", "queued"):
            raise EvaluationStateError(
                f"run {run_id} cannot be started from state {run.status!r}",
                run_id=run_id,
                status=run.status,
            )
        run.status = "queued"
        self.store.save_run(run)
        return run

    def start_run(self, owner_id: str, run_id: str) -> EvaluationRun:
        self.queue_run(owner_id, run_id)
        return self.process_run(owner_id, run_id)

    def process_run(self, owner_id: str, run_id: str) -> EvaluationRun:
        owner = validate_owner_id(owner_id)
        run = self.get_run(owner, run_id)
        if run.status not in ("queued", "planned"):
            raise EvaluationStateError(
                f"run {run_id} cannot be processed from state {run.status!r}",
                run_id=run_id,
                status=run.status,
            )
        run.status = "running"
        run.started_at = utc_now()
        run.environment = environment_snapshot()
        self.store.save_run(run)
        run_dir = self._run_dir(run_id)
        if run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)
        run_dir.mkdir(parents=True, exist_ok=True)

        items: list[ItemResult] = []
        window: Any = None
        try:
            datasets = [self._resolve_run_dataset(owner, ref) for ref in run.datasets]
            items_to_run: list[EvaluationItem] = []
            for dataset in datasets:
                items_to_run.extend(dataset.items)
            categories = {item.category for item in items_to_run}
            model_categories = categories & MODEL_CATEGORIES
            model_id: str | None = None
            if model_categories:
                model_id = self._ensure_model(run)
            run.model_id = model_id
            self.store.save_run(run)

            window = self.telemetry.open_window()
            monitor = (
                self.telemetry.monitor(window)
                if hasattr(self.telemetry, "monitor")
                else nullcontext()
            )
            with monitor:
                rag_manager = None
                rag_generator = None
                knowledge_manager = None
                if "rag_retrieval" in categories or "agent_reliability" in categories:
                    knowledge_manager = self._build_rag_manager(run_dir, owner, datasets, run)
                if "rag_retrieval" in categories:
                    rag_manager = knowledge_manager
                    rag_generator = self._rag_generator(run)
                conversation_manager = None
                if "context_retention" in categories:
                    conversation_manager = self._build_conversation_manager(run_dir, run)
                tool_manager = None
                if "agent_reliability" in categories:
                    tool_manager = self._build_tool_manager(run_dir, run, knowledge_manager)

                for position, item in enumerate(items_to_run):
                    result = self._execute_item(
                        run=run,
                        item=item,
                        position=position,
                        rag_manager=rag_manager,
                        rag_generator=rag_generator,
                        conversation_manager=conversation_manager,
                        tool_manager=tool_manager,
                    )
                    items.append(result)
                    self.store.save_item(result, position)
                    run.completed_items = sum(1 for entry in items if entry.error is None)
                    run.failed_items = len(items) - run.completed_items
                    self.store.save_run(run)

            run_window = self._window_dict(window)
            summary = reporting.build_summary(items, run_window=run_window, human=[])
            run.summary = summary
            run.status = "completed"
            run.completed_at = utc_now()
            run.completed_items = sum(1 for entry in items if entry.error is None)
            run.failed_items = len(items) - run.completed_items
            self.store.save_run(run)
            logger.info(
                "evaluation.run.completed run=%s owner=%s items=%s failed=%s",
                run_id,
                owner,
                len(items),
                run.failed_items,
            )
        except Exception as exc:  # noqa: BLE001 - recorded as a failed run
            logger.error(
                "evaluation.run.failed run=%s owner=%s error=%s",
                run_id,
                owner,
                exc,
            )
            run.status = "failed"
            run.error = f"{type(exc).__name__}: {exc}"
            run.completed_at = utc_now()
            run.completed_items = sum(1 for entry in items if entry.error is None)
            run.failed_items = len(items) - run.completed_items
            if window is not None and not hasattr(self.telemetry, "monitor"):
                window = self.telemetry.close_window(window)
            self.store.save_run(run)
        return run

    def _run_dir(self, run_id: str) -> Path:
        return self.settings.evaluation_directory / "runs" / run_id

    def _resolve_run_dataset(self, owner: str, ref: DatasetRef) -> EvaluationDataset:
        dataset = self._resolve_dataset(owner, ref.dataset_id)
        digest = dataset.sha256 or canonical_dataset_sha256(dataset)
        if digest != ref.sha256:
            raise EvaluationDatasetError(
                f"dataset {ref.dataset_id!r} changed since the run was created "
                f"(expected {ref.sha256}, found {digest})"
            )
        return dataset

    def _isolated_settings(self, run_dir: Path, run: EvaluationRun) -> Settings:
        data_dir = run_dir / "isolated"
        data_dir.mkdir(parents=True, exist_ok=True)
        isolated = self.settings.model_copy(
            update={
                "data_dir": data_dir,
                "session_db_path": None,
                "knowledge_db_path": None,
                "knowledge_files_dir": None,
                "tool_db_path": None,
                "tool_files_dir": None,
                "session_context_tokens": run.settings.max_context_tokens,
                "session_reserved_output_tokens": min(run.settings.max_tokens, 512),
            }
        )
        isolated.ensure_directories()
        return isolated

    def _ensure_model(self, run: EvaluationRun) -> str:
        if self.engine is None:
            raise EvaluationModelUnavailableError(
                "no inference engine is configured for evaluation; model-backed "
                "categories cannot run"
            )
        requested = run.requested_model_id
        loaded: str | None = None
        backend_available: bool | None = None
        backend_reason: str | None = None
        try:
            status = self.engine.status()
            loaded = _field(status, "loaded_model")
            backend_available = _field(status, "backend_available")
            backend_reason = _field(status, "backend_reason")
        except Exception as exc:  # noqa: BLE001 - surfaced as unavailable
            backend_reason = f"{type(exc).__name__}: {exc}"
        if loaded is not None and (requested is None or requested == loaded):
            return str(loaded)
        target = requested or self.default_model_id()
        if loaded is not None and loaded != target:
            raise EvaluationModelUnavailableError(
                f"model {loaded!r} is loaded but the run requested {target!r}; unload it "
                f"or request {loaded!r}"
            )
        if not run.settings.load_model:
            raise EvaluationModelUnavailableError(
                f"model {target!r} is not loaded and load_model is false"
            )
        if self.model_manager is None:
            reason = backend_reason or "no model manager is configured"
            raise EvaluationModelUnavailableError(
                f"model {target!r} is not loaded and cannot be loaded: {reason}"
            )
        if backend_available is False:
            raise EvaluationModelUnavailableError(
                f"model {target!r} cannot be loaded: {backend_reason or 'backend unavailable'}"
            )
        try:
            self.model_manager.load(target)
        except Exception as exc:  # noqa: BLE001 - surfaced as model unavailable
            raise EvaluationModelUnavailableError(
                f"could not load model {target!r} for evaluation: {exc}"
            ) from exc
        loaded_model = getattr(self.model_manager, "loaded_model", None)
        loaded_id = _field(loaded_model, "model_id") if loaded_model is not None else None
        if loaded_id:
            return str(loaded_id)
        try:
            status = self.engine.status()
            loaded_id = _field(status, "loaded_model")
        except Exception:  # noqa: BLE001
            loaded_id = None
        if not loaded_id:
            raise EvaluationModelUnavailableError(
                f"model {target!r} did not become ready after load"
            )
        return str(loaded_id)

    def _options(self, run: EvaluationRun) -> GenerationOptions:
        return GenerationOptions(
            max_tokens=run.settings.max_tokens,
            temperature=run.settings.temperature,
            top_p=run.settings.top_p,
            repetition_penalty=run.settings.repetition_penalty,
            seed=run.settings.seed,
        )

    def _window_dict(self, window: Any) -> dict[str, Any]:
        if window is None:
            return {}
        after = window.after or window.before
        return {
            "before": window.before.to_dict(),
            "after": after.to_dict(),
            "peak_process_rss_mb": window.peak_process_rss_mb,
            "peak_gpu_vram_used_mb": window.peak_gpu_vram_used_mb,
        }

    def _execute_item(
        self,
        *,
        run: EvaluationRun,
        item: EvaluationItem,
        position: int,
        rag_manager: KnowledgeManager | None,
        rag_generator: Any,
        conversation_manager: ConversationManager | None,
        tool_manager: ToolManager | None,
    ) -> ItemResult:
        result = ItemResult(
            run_id=run.run_id,
            item_id=item.item_id,
            category=item.category,
            prompt=item.prompt,
        )
        window = self.telemetry.open_window() if hasattr(self.telemetry, "open_window") else None
        monitor = (
            self.telemetry.monitor(window)
            if window is not None and hasattr(self.telemetry, "monitor")
            else nullcontext()
        )
        started = time.perf_counter()
        try:
            with monitor:
                if item.category == "agent_reliability":
                    self._run_agent_item(item, result, tool_manager)
                elif item.category == "rag_retrieval":
                    self._run_rag_item(item, result, run, rag_manager, rag_generator)
                elif item.category == "context_retention":
                    self._run_context_item(item, result, run, conversation_manager)
                else:
                    self._run_generation_item(item, result, run)
        except Exception as exc:  # noqa: BLE001 - recorded per item, no scores invented
            result.error = f"{type(exc).__name__}: {exc}"
            result.trace["exception"] = result.error
            logger.warning(
                "evaluation.item.error run=%s item=%s position=%s error=%s",
                run.run_id,
                item.item_id,
                position,
                result.error,
            )
        finally:
            if window is not None and not hasattr(self.telemetry, "monitor"):
                window = self.telemetry.close_window(window)
            if result.latency_ms is None:
                result.latency_ms = (time.perf_counter() - started) * 1000
            if window is not None:
                after = window.after or window.before
                result.process_rss_mb_before = window.before.process_rss_mb
                result.process_rss_mb_after = after.process_rss_mb
                result.process_rss_mb_peak = window.peak_process_rss_mb
                result.gpu_vram_used_mb_before = window.before.gpu_vram_used_mb
                result.gpu_vram_used_mb_after = after.gpu_vram_used_mb
                result.gpu_vram_used_mb_peak = window.peak_gpu_vram_used_mb
        return result

    # -------------------------------------------------------- generation items
    def _apply_generation_stats(
        self,
        result: ItemResult,
        generation: Any,
        *,
        wall_ms: float,
    ) -> None:
        stats = _field(generation, "stats")
        if stats is not None:
            result.prompt_tokens = _field(stats, "prompt_tokens")
            result.completion_tokens = _field(stats, "completion_tokens")
            result.tokens_per_second = _field(stats, "tokens_per_second")
            result.usage_source = _field(stats, "usage_source")
        if result.usage_source is None:
            result.usage_source = "unknown"
        result.trace["runtime_duration_ms"] = _field(stats, "duration_ms")
        result.trace["wall_latency_ms"] = wall_ms
        result.finish_reason = _field(generation, "finish_reason")
        if result.finish_reason is not None and hasattr(result.finish_reason, "value"):
            result.finish_reason = result.finish_reason.value

    def _run_generation_item(
        self,
        item: EvaluationItem,
        result: ItemResult,
        run: EvaluationRun,
    ) -> None:
        if self.engine is None:
            raise EvaluationModelUnavailableError("no inference engine is configured")
        options = self._options(run)
        prompt = item.prompt
        if item.reference_text and item.reference_text not in prompt:
            prompt = f"{prompt}\n\nReference note: {item.reference_text}"
        started = time.perf_counter()
        generation = self.engine.generate(
            prompt,
            options,
            system_prompt=item.system_prompt,
        )
        wall_ms = (time.perf_counter() - started) * 1000
        response = str(_field(generation, "text", "") or "")
        result.response = response
        result.latency_ms = wall_ms
        self._apply_generation_stats(result, generation, wall_ms=wall_ms)
        result.trace.update(
            {
                "kind": "generation",
                "model_id": run.model_id,
                "prompt": prompt,
                "system_prompt": item.system_prompt,
                "device": _field(generation, "device"),
            }
        )
        if not response.strip():
            result.error = "model returned an empty response"
            return
        if item.category == "answer_relevance":
            result.automated_scores = scoring.score_answer_relevance(item, response)
        elif item.category == "instruction_following":
            result.automated_scores = scoring.score_instruction_following(item, response)
        elif item.category == "factual_consistency":
            result.automated_scores = scoring.score_factual_consistency(item, response)
        elif item.category == "hallucination":
            result.automated_scores = scoring.score_hallucination(item, response)
        elif item.category == "reasoning":
            result.automated_scores = scoring.score_reasoning(item, response)
        else:
            result.automated_scores = scoring.score_answer_relevance(item, response)

    # ----------------------------------------------------------------- context
    def _build_conversation_manager(self, run_dir: Path, run: EvaluationRun) -> ConversationManager:
        if self.engine is None:
            raise EvaluationModelUnavailableError("no inference engine is configured")
        isolated = self._isolated_settings(run_dir, run)
        session_manager = SessionManager(settings=isolated)
        generator = engine_generator(self.engine, self._options(run))
        return ConversationManager(
            sessions=session_manager,
            settings=isolated,
            generator=generator,
        )

    def _run_context_item(
        self,
        item: EvaluationItem,
        result: ItemResult,
        run: EvaluationRun,
        conversation_manager: ConversationManager | None,
    ) -> None:
        if conversation_manager is None:
            raise EvaluationModelUnavailableError("conversation manager is not configured")
        turns = item.turns or [item.prompt]
        session = conversation_manager.sessions.create_session(
            EVAL_OWNER,
            title=f"eval-{item.item_id}",
            system_instructions=item.system_prompt,
            max_context_tokens=run.settings.max_context_tokens,
            reserved_output_tokens=min(run.settings.max_tokens, 512),
        )
        started = time.perf_counter()
        replies: list[str] = []
        trace_turns: list[dict[str, Any]] = []
        prompt_tokens = 0
        completion_tokens = 0
        saw_prompt = True
        saw_completion = True
        tps_values: list[float] = []
        saw_tps = True
        usage_sources: list[str] = []
        try:
            for turn in turns:
                chat = conversation_manager.send(session.session_id, EVAL_OWNER, turn)
                reply_text = chat.reply.content
                replies.append(reply_text)
                tokens = (chat.reply.metadata or {}).get("generation", {}).get("tokens") or {}
                trace_turns.append(
                    {
                        "user": turn,
                        "assistant": reply_text,
                        "tokens": tokens,
                        "context_tokens": getattr(chat.context, "total_tokens", None),
                    }
                )
                if tokens.get("prompt_tokens") is not None:
                    prompt_tokens += int(tokens["prompt_tokens"])
                else:
                    saw_prompt = False
                if tokens.get("completion_tokens") is not None:
                    completion_tokens += int(tokens["completion_tokens"])
                else:
                    saw_completion = False
                if tokens.get("tokens_per_second") is not None:
                    tps_values.append(float(tokens["tokens_per_second"]))
                else:
                    saw_tps = False
                if tokens.get("usage_source"):
                    usage_sources.append(str(tokens["usage_source"]))
        finally:
            with suppress(MieError):
                conversation_manager.sessions.delete_session(session.session_id, EVAL_OWNER)
        wall_ms = (time.perf_counter() - started) * 1000
        result.latency_ms = wall_ms
        result.response = replies[-1] if replies else None
        result.prompt_tokens = prompt_tokens if saw_prompt else None
        result.completion_tokens = completion_tokens if saw_completion else None
        result.tokens_per_second = (
            sum(tps_values) / len(tps_values) if saw_tps and tps_values else None
        )
        result.usage_source = usage_sources[-1] if usage_sources else "unknown"
        result.trace.update(
            {
                "kind": "conversation",
                "model_id": run.model_id,
                "session_id": session.session_id,
                "turns": trace_turns,
            }
        )
        if not result.response:
            result.error = "conversation returned no reply"
            return
        result.automated_scores = scoring.score_context_retention(item, result.response)

    # --------------------------------------------------------------------- RAG
    def _build_rag_manager(
        self,
        run_dir: Path,
        owner: str,
        datasets: list[EvaluationDataset],
        run: EvaluationRun,
    ) -> KnowledgeManager:
        isolated = self._isolated_settings(run_dir, run)
        manager = KnowledgeManager.from_settings(isolated)
        ingested: set[str] = set()
        for dataset in datasets:
            has_knowledge_item = any(
                item.category in ("rag_retrieval", "agent_reliability") for item in dataset.items
            )
            if not has_knowledge_item or not dataset.corpus_files:
                continue
            for path in resolve_corpus_files(dataset):
                if path.name in ingested:
                    continue
                manager.ingest(EVAL_OWNER, path.name, path.read_bytes())
                ingested.add(path.name)
        if not ingested:
            for path in sorted(CORPUS_DIR.glob("*")):
                if path.is_file():
                    manager.ingest(EVAL_OWNER, path.name, path.read_bytes())
                    ingested.add(path.name)
        return manager

    def _rag_generator(self, run: EvaluationRun) -> Any:
        if self.engine is None:
            raise EvaluationModelUnavailableError("no inference engine is configured")
        options = self._options(run)
        state: dict[str, Any] = {}

        def generate(prompt: str, system_prompt: str = "") -> Any:
            started = time.perf_counter()
            generation = self.engine.generate(prompt, options, system_prompt=system_prompt or None)
            state["wall_ms"] = (time.perf_counter() - started) * 1000
            state["prompt"] = prompt
            state["system_prompt"] = system_prompt
            return generation

        generate.state = state  # type: ignore[attr-defined]
        return generate

    def _run_rag_item(
        self,
        item: EvaluationItem,
        result: ItemResult,
        run: EvaluationRun,
        rag_manager: KnowledgeManager | None,
        rag_generator: Any,
    ) -> None:
        if rag_manager is None:
            raise EvaluationModelUnavailableError("RAG manager is not configured")
        state = getattr(rag_generator, "state", {}) if rag_generator is not None else {}
        state.clear()
        started = time.perf_counter()
        answer = rag_manager.answer(
            EVAL_OWNER,
            item.prompt,
            limit=run.settings.rag_top_k,
            generate=not item.unanswerable,
            generator=rag_generator,
        )
        wall_ms = (time.perf_counter() - started) * 1000
        hits = answer.retrieval.hits if answer.retrieval else []
        returned_documents = [hit.filename for hit in hits]
        hit_documents = [hit.filename for hit in sorted(hits, key=lambda h: h.score, reverse=True)]
        facts = answer.retrieved_facts
        passages = [fact.passage for fact in facts]
        result.response = answer.model_answer
        result.error = answer.generation_error
        result.latency_ms = answer.elapsed_ms if answer.elapsed_ms is not None else wall_ms
        generation_stats = answer.generation_stats or {}
        tokens = generation_stats.get("tokens") if isinstance(generation_stats, dict) else None
        if isinstance(tokens, dict):
            result.prompt_tokens = tokens.get("prompt_tokens")
            result.completion_tokens = tokens.get("completion_tokens")
            result.tokens_per_second = tokens.get("tokens_per_second")
            result.usage_source = tokens.get("usage_source", "unknown")
        result.finish_reason = (
            generation_stats.get("finish_reason") if isinstance(generation_stats, dict) else None
        )
        result.trace.update(
            {
                "kind": "rag",
                "model_id": run.model_id,
                "query": item.prompt,
                "prompt": state.get("prompt"),
                "system_prompt": state.get("system_prompt"),
                "hits": [
                    {
                        "filename": hit.filename,
                        "locator": hit.locator,
                        "chunk_index": hit.chunk_index,
                        "score": hit.score,
                        "text": hit.text,
                    }
                    for hit in hits
                ],
                "citations": [citation.model_dump(mode="json") for citation in answer.citations],
                "cited_source_ids": answer.cited_source_ids,
                "invalid_citations": answer.invalid_citations,
                "answer_kind": answer.answer_kind,
                "conclusion_status": answer.conclusion_status,
                "model_generated": answer.model_generated,
                "generation_error": answer.generation_error,
                "retrieval_elapsed_ms": answer.retrieval_elapsed_ms,
                "generation_elapsed_ms": answer.generation_elapsed_ms,
                "retrieved_facts": [fact.model_dump(mode="json") for fact in facts],
                "note": answer.note,
                "wall_latency_ms": wall_ms,
            }
        )
        result.automated_scores = scoring.score_rag_retrieval(
            item,
            returned_documents=returned_documents,
            hit_documents=hit_documents,
            returned_passages=passages,
            retrieved_any=bool(facts) or bool(answer.retrieval and answer.retrieval.found),
        ) + scoring.score_rag_answer_grounding(
            item,
            model_answer=answer.model_answer,
            passages=passages,
            invalid_citations=answer.invalid_citations,
            cited_source_ids=answer.cited_source_ids,
            model_generated=answer.model_generated,
        )

    # ------------------------------------------------------------------- agent
    def _build_tool_manager(
        self,
        run_dir: Path,
        run: EvaluationRun,
        knowledge: KnowledgeManager | None,
    ) -> ToolManager:
        isolated = self._isolated_settings(run_dir, run)
        return ToolManager(isolated, knowledge=knowledge)

    def _run_agent_item(
        self,
        item: EvaluationItem,
        result: ItemResult,
        tool_manager: ToolManager | None,
    ) -> None:
        if tool_manager is None:
            raise EvaluationError("tool manager is not configured")
        started = time.perf_counter()
        ok = True
        output: dict[str, Any] | None = None
        error_code: str | None = None
        error_message: str | None = None
        try:
            tool_result = tool_manager.execute(
                EVAL_OWNER,
                item.tool_name or "",
                dict(item.tool_arguments),
            )
            output = dict(tool_result.output)
            duration_ms = tool_result.duration_ms
        except MieError as exc:
            ok = False
            error_code = getattr(exc, "code", exc.__class__.__name__)
            error_message = str(exc)
            duration_ms = (time.perf_counter() - started) * 1000
        wall_ms = (time.perf_counter() - started) * 1000
        result.latency_ms = duration_ms
        result.trace.update(
            {
                "kind": "tool_call",
                "tool_name": item.tool_name,
                "arguments": item.tool_arguments,
                "ok": ok,
                "output": output,
                "output_untrusted": True,
                "error_code": error_code,
                "error_message": error_message,
                "wall_latency_ms": wall_ms,
            }
        )
        result.automated_scores = scoring.score_agent_execution(
            item,
            ok=ok,
            output=output,
            error_code=error_code,
            duration_ms=duration_ms,
        )

    # ------------------------------------------------------------------ human
    def add_human_evaluation(
        self,
        owner_id: str,
        run_id: str,
        item_id: str,
        request: HumanEvaluationRequest,
    ) -> HumanEvaluation:
        run = self.get_run(owner_id, run_id)
        item = self.store.get_item(run.owner_id, run.run_id, item_id)
        if item is None:
            raise EvaluationItemNotFoundError(
                f"item {item_id!r} not found in run {run_id!r}",
                item_id=item_id,
                run_id=run_id,
            )
        if request.score is None and not request.rubric_scores and not request.notes:
            raise EvaluationError("human evaluation needs a score, rubric scores or notes")
        for key, value in request.rubric_scores.items():
            if not 0.0 <= value <= 1.0:
                raise EvaluationError(f"rubric score {key!r} must be between 0 and 1")
        evaluation = HumanEvaluation(
            run_id=run.run_id,
            item_id=item_id,
            reviewer=request.reviewer.strip(),
            score=request.score,
            rubric_scores=dict(request.rubric_scores),
            notes=request.notes,
            updated_at=utc_now(),
        )
        self.store.save_human(run.owner_id, evaluation)
        return evaluation

    def list_human_evaluations(self, owner_id: str, run_id: str) -> list[HumanEvaluation]:
        run = self.get_run(owner_id, run_id)
        return self.store.list_human(run.owner_id, run.run_id)

    # ---------------------------------------------------------------- reporting
    def get_items(self, owner_id: str, run_id: str) -> list[ItemResult]:
        run = self.get_run(owner_id, run_id)
        return self.store.list_items(run.owner_id, run.run_id)

    def get_report(self, owner_id: str, run_id: str) -> BenchmarkReport:
        run = self.get_run(owner_id, run_id)
        items = self.store.list_items(run.owner_id, run.run_id)
        human = self.store.list_human(run.owner_id, run.run_id)
        return reporting.build_report(run, items, human)

    def compare_runs(
        self,
        owner_id: str,
        baseline_run_id: str,
        candidate_run_id: str,
    ) -> RunComparison:
        baseline_run = self.get_run(owner_id, baseline_run_id)
        candidate_run = self.get_run(owner_id, candidate_run_id)
        for run in (baseline_run, candidate_run):
            if run.status != "completed":
                raise EvaluationStateError(
                    f"run {run.run_id} is {run.status!r}; comparison needs completed runs",
                    run_id=run.run_id,
                    status=run.status,
                )
        baseline_report = self.get_report(baseline_run.owner_id, baseline_run.run_id)
        candidate_report = self.get_report(candidate_run.owner_id, candidate_run.run_id)
        return reporting.compare_reports(baseline_report, candidate_report)

    def check_regression(
        self,
        owner_id: str,
        candidate_run_id: str,
        *,
        baseline_run_id: str | None = None,
        tolerance: float = 0.05,
    ) -> RegressionReport:
        if tolerance <= 0 or tolerance > 1:
            raise EvaluationError("tolerance must be greater than 0 and at most 1")
        candidate_run = self.get_run(owner_id, candidate_run_id)
        if candidate_run.status != "completed":
            raise EvaluationStateError(
                f"run {candidate_run.run_id} is {candidate_run.status!r}; regression "
                "needs a completed candidate run",
                run_id=candidate_run.run_id,
                status=candidate_run.status,
            )
        candidate_report = self.get_report(candidate_run.owner_id, candidate_run.run_id)
        baseline_report: BenchmarkReport | None = None
        if baseline_run_id is not None:
            baseline_run = self.get_run(owner_id, baseline_run_id)
            if baseline_run.status != "completed":
                raise EvaluationStateError(
                    f"baseline run {baseline_run.run_id} is {baseline_run.status!r}",
                    run_id=baseline_run.run_id,
                    status=baseline_run.status,
                )
            baseline_report = self.get_report(baseline_run.owner_id, baseline_run.run_id)
        else:
            signature = {(ref.dataset_id, ref.sha256) for ref in candidate_run.datasets}
            compatible_runs: list[EvaluationRun] = []
            for run in self.store.list_runs(candidate_run.owner_id, limit=500):
                if run.run_id == candidate_run.run_id or run.status != "completed":
                    continue
                if run.created_at > candidate_run.created_at:
                    continue
                other_signature = {(ref.dataset_id, ref.sha256) for ref in run.datasets}
                if other_signature == signature:
                    compatible_runs.append(run)
            same_model = [run for run in compatible_runs if run.model_id == candidate_run.model_id]
            selected_runs = same_model or compatible_runs
            if selected_runs:
                baseline_report = self.get_report(
                    selected_runs[0].owner_id, selected_runs[0].run_id
                )
        return reporting.regression_check(baseline_report, candidate_report, tolerance=tolerance)

    def export_results(self, owner_id: str, run_id: str, *, fmt: str = "json") -> ExportResult:
        if fmt not in ("json", "csv"):
            raise EvaluationError("export format must be 'json' or 'csv'")
        report = self.get_report(owner_id, run_id)
        exports_dir = self.settings.evaluation_directory / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{report.run.run_id}_evaluation.{fmt}"
        path = exports_dir / filename
        if fmt == "json":
            content = reporting.export_json(report)
            media_type = "application/json"
        else:
            content = reporting.export_csv(report)
            media_type = "text/csv"
        try:
            path.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise EvaluationError(f"could not write export: {exc}") from exc
        return ExportResult(
            run_id=report.run.run_id,
            format=fmt,  # type: ignore[arg-type]
            filename=filename,
            media_type=media_type,
            size_bytes=path.stat().st_size,
            path=str(path),
        )

    def status(self, owner_id: str) -> EvaluationStatus:
        owner = validate_owner_id(owner_id)
        loaded_model: str | None = None
        backend_available: bool | None = None
        backend_reason: str | None = None
        if self.engine is not None:
            try:
                engine_status = self.engine.status()
                loaded_model = _field(engine_status, "loaded_model")
                backend_available = _field(engine_status, "backend_available")
                backend_reason = _field(engine_status, "backend_reason")
            except Exception as exc:  # noqa: BLE001
                backend_reason = f"{type(exc).__name__}: {exc}"
        return EvaluationStatus(
            default_model_id=self.default_model_id(),
            loaded_model=loaded_model,
            backend_available=backend_available,
            backend_reason=backend_reason,
            dataset_count=len(self.builtin_datasets) + len(self.store.list_custom_datasets(owner)),
            run_count=self.store.count_runs(owner),
            storage_path=str(self.settings.evaluation_database_path),
        )
