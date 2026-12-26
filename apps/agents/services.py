"""The autonomous execution engine: plan, execute, criticise, correct, deliver.

The engine is checkpointed: every model action is persisted before it runs, so
a run can pause on a human approval and resume exactly where it stopped, even
in another process.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

from asgiref.sync import async_to_sync
from channels.layers import get_channel_layer
from django.conf import settings
from django.db import transaction
from django.utils import timezone

from apps.core.inference import backend_for
from apps.knowledge import services as knowledge
from apps.memory import services as memory
from inference.base import Backend, ChatMessage, Generation

from .models import Approval, Artifact, Run, RunEvent, Step, ToolCall
from .planner import Planner, PlanResult, extract_json, normalise_action
from .roles import role_for
from .tools import ASK, ToolContext, ToolError, execute_tool, get_tool, tool_catalogue

logger = logging.getLogger(__name__)


class ApprovalRequired(Exception):
    """Raised when the engine pauses to wait for a human decision."""

    def __init__(self, approval: Approval) -> None:
        self.approval = approval
        super().__init__(f"run {approval.run_id} paused for approval {approval.pk}")


@dataclass
class EngineResult:
    status: str
    result: str = ""
    error: str = ""
    paused_approval: Approval | None = None


def emit(run: Run, event_type: str, **payload) -> RunEvent:
    event = RunEvent.objects.create(run=run, event_type=event_type, payload=payload)
    try:
        async_to_sync(get_channel_layer().group_send)(
            f"run-{run.pk}", {"type": "run.event", "event_type": event_type, "payload": payload}
        )
    except Exception:  # channel layer is best-effort; the DB row is the truth
        logger.debug("channel layer unavailable for run %s", run.pk)
    return event


def tool_context_for(run: Run, step: Step | None = None) -> ToolContext:
    workspace = run.workspace_path().resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    def record_artifact(relative: str, path) -> None:
        import hashlib

        data = path.read_bytes()
        Artifact.objects.update_or_create(
            run=run,
            relative_path=relative,
            defaults={
                "step": step,
                "name": path.name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            },
        )

    return ToolContext(
        run_id=run.pk,
        workspace=workspace,
        timeout=settings.AI_SHELL_TIMEOUT,
        allowlist=set(settings.AI_HTTP_ALLOWLIST) | {"127.0.0.1", "localhost"},
        search_knowledge=lambda query: knowledge.search(query, top_k=5, user=run.created_by),
        recall_memory=lambda query: memory.recall(query, limit=5, user=run.created_by),
        record_artifact=record_artifact,
    )


class RunEngine:
    def __init__(self, run: Run, backend: Backend | None = None) -> None:
        self.run = run
        self.backend = backend or backend_for(run.backend, run.model)
        self.max_retries = settings.AI_STEP_MAX_RETRIES

    # ---- helpers ----------------------------------------------------------
    def _usage(self, generation: Generation) -> None:
        Run.objects.filter(pk=self.run.pk).update(
            prompt_tokens=self.run.prompt_tokens + generation.usage.prompt_tokens,
            completion_tokens=self.run.completion_tokens + generation.usage.completion_tokens,
        )
        self.run.refresh_from_db(fields=("prompt_tokens", "completion_tokens"))

    def _context(self) -> str:
        parts: list[str] = []
        hits = knowledge.search(self.run.objective, top_k=4, user=self.run.created_by)
        if hits:
            parts.append("Knowledge base context:\n" + knowledge.context_block(hits, max_chars=2500))
        recalled = memory.recall(self.run.objective, limit=5, user=self.run.created_by)
        if recalled:
            parts.append("Relevant memory:\n" + "\n".join(f"- {m.content[:300]}" for m in recalled))
        return "\n\n".join(parts)

    # ---- planning ---------------------------------------------------------
    def plan(self) -> PlanResult:
        run = self.run
        run.status = Run.Status.PLANNING
        run.started_at = run.started_at or timezone.now()
        run.save(update_fields=("status", "started_at", "updated_at"))
        emit(run, "planning_started")

        context = self._context()
        planner = Planner(self.backend, max_steps=run.max_steps)
        plan, generation = planner.plan(run.objective, context=context)
        if generation:
            self._usage(generation)
        run.attempts += 1

        with transaction.atomic():
            run.plan = [
                {
                    "index": step.index,
                    "title": step.title,
                    "agent": step.agent,
                    "tool": step.tool,
                    "input": step.input,
                    "acceptance": step.acceptance,
                }
                for step in plan.steps
            ]
            run.save(update_fields=("plan", "attempts", "updated_at"))
            Step.objects.filter(run=run).delete()
            for planned in plan.steps:
                Step.objects.create(
                    run=run,
                    index=planned.index,
                    title=planned.title,
                    agent_slug=planned.agent,
                    tool=planned.tool,
                    input=planned.input,
                    acceptance=planned.acceptance,
                )
        emit(run, "plan_ready", source=plan.source, steps=run.plan)
        return plan

    # ---- execution --------------------------------------------------------
    def start(self) -> EngineResult:
        run = self.run
        if not run.steps.exists():
            self.plan()
        run.status = Run.Status.RUNNING
        run.save(update_fields=("status", "updated_at"))
        return self._execute()

    def resume(self) -> EngineResult:
        """Continue after a human decision on the paused tool call."""
        run = self.run
        pending = (
            ToolCall.objects.filter(step__run=run, status=ToolCall.Status.PENDING)
            .select_related("step")
            .order_by("id")
            .first()
        )
        if pending is None:
            return self.start()
        approval = Approval.objects.filter(tool_call=pending).order_by("-id").first()
        run.status = Run.Status.RUNNING
        run.save(update_fields=("status", "updated_at"))
        emit(run, "run_resumed", step=pending.step.index)
        return self._execute(resume_step=pending.step)

    def _execute(self, resume_step: Step | None = None) -> EngineResult:
        run = self.run
        steps = list(run.steps.order_by("index"))
        start_index = resume_step.index if resume_step else 1
        for step in steps:
            if step.index < start_index and step.status not in {Step.Status.DONE, Step.Status.SKIPPED}:
                continue
            if step.status == Step.Status.DONE and not (resume_step and step.pk == resume_step.pk):
                continue
            outcome = self._run_step(step)
            if outcome.paused:
                return EngineResult(status=Run.Status.AWAITING_APPROVAL, paused_approval=outcome.approval)
            if not outcome.ok:
                return self._fail(outcome.error)
        if not run.result:
            return self._finalize_from_steps()
        return self._complete(run.result)

    # ---- one step ---------------------------------------------------------
    def _run_step(self, step: Step) -> _StepOutcome:
        run = self.run
        role = role_for(step.agent_slug)
        step.status = Step.Status.RUNNING
        step.started_at = step.started_at or timezone.now()
        step.save(update_fields=("status", "started_at", "updated_at"))
        emit(run, "step_started", step=step.index, title=step.title, agent=step.agent_slug)

        observations: list[str] = []
        diagnosis = ""
        pending_call = (
            ToolCall.objects.filter(step=step, status=ToolCall.Status.PENDING).order_by("id").first()
        )

        for attempt in range(step.retries, self.max_retries + 1):
            step.retries = attempt
            step.save(update_fields=("retries", "updated_at"))

            if pending_call is not None:
                tool_call, action = pending_call, {"tool": pending_call.tool, "args": pending_call.args}
                pending_call = None
            else:
                try:
                    action = self._ask_agent(step, role.prompt, observations, diagnosis)
                except ToolError as exc:
                    observations.append(f"MODEL OUTPUT REJECTED: {exc}")
                    if attempt >= self.max_retries:
                        step.status = Step.Status.FAILED
                        step.output = "\n".join(observations)[-4000:]
                        step.finished_at = timezone.now()
                        step.save(update_fields=("status", "output", "finished_at", "updated_at"))
                        return _StepOutcome(ok=False, error=f"step {step.index} produced no valid action")
                    diagnosis = (
                        "Your reply was not a valid JSON action. Reply with exactly one JSON object: "
                        '{"tool": "<tool_name>", "args": {...}} or {"final": "<result>"}'
                    )
                    continue
                if "final" in action:
                    step.output = action["final"]
                    step.status = Step.Status.DONE
                    step.finished_at = timezone.now()
                    step.save(update_fields=("output", "status", "finished_at", "updated_at"))
                    emit(run, "step_done", step=step.index, summary=step.output[:300])
                    return _StepOutcome(ok=True)

                tool_name = action.get("tool", "")
                args = action.get("args", {})
                try:
                    spec = get_tool(tool_name)
                except ToolError as exc:
                    observations.append(f"INVALID TOOL: {exc}")
                    diagnosis = f"The tool name '{tool_name}' does not exist. Reply again with a valid tool or final."
                    continue
                if step.tool and tool_name != step.tool and attempt == 0 and spec.name != "finish":
                    # gentle nudge once: the plan expected a specific tool
                    pass
                tool_call = ToolCall.objects.create(step=step, tool=spec.name, args=args, status=ToolCall.Status.RUNNING)
                emit(run, "tool_started", step=step.index, tool=spec.name)

            # policy gate --------------------------------------------------
            try:
                spec = get_tool(tool_call.tool)
            except ToolError as exc:
                # A persisted call can outlive the policy that allowed it.
                tool_call.status = ToolCall.Status.REJECTED
                tool_call.error = str(exc)
                tool_call.save(update_fields=("status", "error"))
                step.status = Step.Status.FAILED
                step.output = str(exc)
                step.finished_at = timezone.now()
                step.save(update_fields=("status", "output", "finished_at", "updated_at"))
                emit(run, "step_failed", step=step.index, error=str(exc))
                return _StepOutcome(ok=False, error=str(exc))
            if spec.policy == ASK:
                approval = Approval.objects.filter(tool_call=tool_call).order_by("-id").first()
                if approval is None:
                    approval = Approval.objects.create(
                        run=run,
                        tool_call=tool_call,
                        reason=f"Agent {role.name} wants to run {tool_call.tool} with {tool_call.args}",
                    )
                    tool_call.status = ToolCall.Status.PENDING
                    tool_call.save(update_fields=("status",))
                if approval.status == Approval.Status.PENDING:
                    run.status = Run.Status.AWAITING_APPROVAL
                    run.save(update_fields=("status", "updated_at"))
                    emit(run, "approval_required", approval_id=approval.pk, tool=tool_call.tool, reason=approval.reason)
                    return _StepOutcome(ok=False, paused=True, approval=approval)
                if approval.status == Approval.Status.REJECTED:
                    tool_call.status = ToolCall.Status.REJECTED
                    tool_call.error = approval.note or "rejected by human reviewer"
                    tool_call.save(update_fields=("status", "error"))
                    observations.append(f"TOOL REJECTED BY HUMAN: {tool_call.error}")
                    diagnosis = "The human reviewer rejected that action. Choose a safer approach or finish."
                    continue
                # approved: fall through and execute
            else:
                tool_call.status = ToolCall.Status.APPROVED
                tool_call.save(update_fields=("status",))

            result = self._execute_tool_call(tool_call)
            observations.append(f"TOOL {tool_call.tool} -> {result.as_text()}")

            if result.ok:
                self._validate_step(step, result)
                if step.status == Step.Status.DONE:
                    emit(run, "step_done", step=step.index, summary=step.output[:300])
                    return _StepOutcome(ok=True)
                diagnosis = ""
                continue

            # failure: self-correction loop -------------------------------
            feedback = self._critique(step, result.error or result.output)
            if attempt >= self.max_retries:
                step.status = Step.Status.FAILED
                step.output = "\n".join(observations)[-4000:]
                step.finished_at = timezone.now()
                step.save(update_fields=("status", "output", "finished_at", "updated_at"))
                emit(run, "step_failed", step=step.index, error=feedback[:300])
                return _StepOutcome(ok=False, error=f"step {step.index} '{step.title}' failed: {feedback}")
            diagnosis = feedback
            emit(run, "step_retry", step=step.index, attempt=attempt + 1, feedback=feedback[:300])

        step.status = Step.Status.FAILED
        step.output = "\n".join(observations)[-4000:]
        step.finished_at = timezone.now()
        step.save(update_fields=("status", "output", "finished_at", "updated_at"))
        return _StepOutcome(ok=False, error=f"step {step.index} exhausted retries")

    def _ask_agent(self, step: Step, system_prompt: str, observations: Sequence[str], diagnosis: str) -> dict:
        run = self.run
        catalogue = [s for s in tool_catalogue(list(role_for(step.agent_slug).tools))]
        system = (
            f"{system_prompt}\n\nTools available to you now:\n"
            + "\n".join(f"- {t['name']}: {t['description']} (policy {t['policy']})" for t in catalogue)
        )
        user = f"Overall objective:\n{run.objective}\n\nYour step {step.index} of {run.steps.count()}: {step.title}\n"
        if step.acceptance:
            user += f"This step is done when: {step.acceptance}\n"
        if diagnosis:
            user += f"\nPrevious attempt failed. Diagnosis to fix: {diagnosis}\n"
        if observations:
            user += "\nObservations so far:\n" + "\n".join(obs[-1500:] for obs in observations[-4:]) + "\n"
        user += "\nReply with exactly one JSON object now."

        generation = self.backend.generate(
            [ChatMessage("system", system), ChatMessage("user", user)],
            max_tokens=settings.AI_MAX_TOKENS,
            temperature=0.2,
        )
        self._usage(generation)
        action = normalise_action(extract_json(generation.text))
        if not action:
            # one repair attempt
            generation = self.backend.generate(
                [
                    ChatMessage("system", system),
                    ChatMessage(
                        "user",
                        user + '\nReturn {"final": "<answer>"} to answer directly, or a JSON object with a listed tool and its arguments.',
                    ),
                ],
                max_tokens=settings.AI_MAX_TOKENS,
                temperature=0.0,
            )
            self._usage(generation)
            action = normalise_action(extract_json(generation.text))
        if not action:
            raise ToolError("agent did not return a valid JSON action")
        return action

    def _execute_tool_call(self, tool_call: ToolCall):
        ctx = tool_context_for(self.run, tool_call.step)
        try:
            result = execute_tool(tool_call.tool, tool_call.args, ctx)
        except ToolError as exc:
            tool_call.status = ToolCall.Status.FAILED
            tool_call.error = str(exc)
            tool_call.duration_ms = 0
            tool_call.save(update_fields=("status", "error", "duration_ms"))
            emit(self.run, "tool_failed", tool=tool_call.tool, error=str(exc)[:300])
            from .tools import ToolResult

            return ToolResult(ok=False, error=str(exc))
        tool_call.status = ToolCall.Status.SUCCEEDED if result.ok else ToolCall.Status.FAILED
        tool_call.result = result.as_text()[:20_000]
        tool_call.error = result.error
        tool_call.duration_ms = result.duration_ms
        tool_call.save(update_fields=("status", "result", "error", "duration_ms"))
        emit(
            self.run,
            "tool_done" if result.ok else "tool_failed",
            tool=tool_call.tool,
            duration_ms=result.duration_ms,
            output=result.output[:300],
        )
        return result

    # ---- critic -----------------------------------------------------------
    def _validate_step(self, step: Step, result) -> None:
        """Deterministic acceptance checks where possible."""
        step.output = (step.output + ("\n" if step.output else "") + result.as_text())[-8000:]
        acceptance = (step.acceptance or "").lower()
        ok = result.ok
        if ok and acceptance and ("file exists" in acceptance or "report file" in acceptance):
            listing = self._workspace_listing()
            ok = listing.strip() != "(workspace empty)"
        if ok:
            step.status = Step.Status.DONE
            step.finished_at = timezone.now()
            step.save(update_fields=("status", "output", "finished_at", "updated_at"))
        else:
            step.save(update_fields=("output", "updated_at"))

    def _workspace_listing(self) -> str:
        from pathlib import Path

        workspace = Path(self.run.workspace)
        if not workspace.exists():
            return "(workspace empty)"
        files = [str(p.relative_to(workspace)).replace("\\", "/") for p in workspace.rglob("*") if p.is_file()]
        return "\n".join(files) or "(workspace empty)"

    def _critique(self, step: Step, error_text: str) -> str:
        prompt = (
            "You are the critic of an autonomous agent. A step failed.\n"
            f"Step: {step.title}\nTool: {step.tool}\nError/observation:\n{error_text[:1500]}\n"
            'Reply with one JSON object: {"ok": false, "feedback": "<one-sentence diagnosis and the fix to try>"}'
        )
        try:
            generation = self.backend.generate([ChatMessage("user", prompt)], max_tokens=200, temperature=0.0)
            self._usage(generation)
            data = extract_json(generation.text)
            if data and data.get("feedback"):
                return str(data["feedback"])
        except Exception as exc:  # noqa: BLE001 - critic must never crash the run
            logger.warning("critic failed: %s", exc)
        return error_text[:500] or "unknown error"

    # ---- completion -------------------------------------------------------
    def _finalize_from_steps(self) -> EngineResult:
        summaries = [f"step {s.index} ({s.agent_slug}): {s.title}\n{s.output[:800]}" for s in self.run.steps.all() if s.output]
        return self._complete("\n\n".join(summaries) or "no output produced")

    def _complete(self, result: str) -> EngineResult:
        run = self.run
        run.status = Run.Status.SUCCEEDED
        run.result = result[:20_000]
        run.error = ""
        run.finished_at = timezone.now()
        run.save(update_fields=("status", "result", "error", "finished_at", "updated_at"))
        memory.remember_task_outcome(run)
        emit(run, "run_succeeded", result=result[:500])
        return EngineResult(status=run.status, result=result)

    def _fail(self, error: str) -> EngineResult:
        run = self.run
        run.status = Run.Status.FAILED
        run.error = error[:5000]
        run.finished_at = timezone.now()
        run.save(update_fields=("status", "error", "finished_at", "updated_at"))
        emit(run, "run_failed", error=error[:500])
        return EngineResult(status=run.status, error=error)


@dataclass
class _StepOutcome:
    ok: bool
    paused: bool = False
    approval: Approval | None = None
    error: str = ""


def decide_approval(approval: Approval, *, approve: bool, decided_by, note: str = "") -> Approval:
    """Record the human decision and unblock (or abort) the run."""
    approval.status = Approval.Status.APPROVED if approve else Approval.Status.REJECTED
    approval.decided_by = decided_by if getattr(decided_by, "pk", None) else None
    approval.decided_at = timezone.now()
    approval.note = note[:2000]
    approval.save(update_fields=("status", "decided_by", "decided_at", "note", "updated_at"))
    emit(approval.run, "approval_decided", approval_id=approval.pk, approved=approve)
    return approval


def run_engine(run: Run, backend: Backend | None = None) -> EngineResult:
    return RunEngine(run, backend).start()


def short_term_memory_for(run: Run, *, user=None) -> None:
    """Store the objective as short-term conversation state."""
    memory.remember(
        scope=memory.MemoryItem.Scope.SHORT,
        kind=memory.MemoryItem.Kind.MESSAGE,
        content=f"Requested task: {run.objective}",
        importance=0.4,
        run=run,
        user=user or run.created_by,
        expires_at=timezone.now() + timedelta(hours=24),
    )
