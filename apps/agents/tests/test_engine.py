"""End-to-end engine tests with the scripted backend.

These tests exercise the real engine, real tool execution, real database rows
and the real approval pause/resume cycle. Only the model is scripted.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.test import TestCase, override_settings

from inference.backends.fake import ScriptedBackend

from apps.agents.models import Approval, Artifact, Run, Step, ToolCall
from apps.agents.planner import Planner, PlanResult
from apps.agents.services import RunEngine, decide_approval
from apps.core.testing import scratch_dir

WORKSPACE = scratch_dir("ai-engine-")


def plan_json(steps: list[dict]) -> str:
    return json.dumps({"steps": steps})


def action_json(**kwargs) -> str:
    return json.dumps(kwargs)


@override_settings(AI_WORKSPACE_ROOT=WORKSPACE, AI_STEP_MAX_RETRIES=2)
class EngineTests(TestCase):
    def make_run(self, objective: str = "Write a greeting file and verify it exists") -> Run:
        return Run.objects.create(objective=objective, backend="scripted", model="scripted", max_steps=6)

    def test_approval_pauses_then_resumes_and_persists(self) -> None:
        run = self.make_run()
        backend = ScriptedBackend([
            plan_json([{
                "title": "Create greeting file",
                "agent": "coding",
                "tool": "write_file",
                "input": "write hello.txt with a greeting",
                "acceptance": "file exists",
            }]),
            action_json(tool="write_file", args={"path": "hello.txt", "content": "hello from the agent"}),
        ])
        engine = RunEngine(run, backend)

        result = engine.start()
        run.refresh_from_db()

        self.assertEqual(result.status, Run.Status.AWAITING_APPROVAL)
        self.assertEqual(run.status, Run.Status.AWAITING_APPROVAL)
        self.assertEqual(run.steps.count(), 1)
        self.assertFalse((run.workspace_path() / "hello.txt").exists(), "file must not be written before approval")
        approval = Approval.objects.get(run=run)
        self.assertEqual(approval.status, Approval.Status.PENDING)
        self.assertEqual(ToolCall.objects.get(step__run=run).status, ToolCall.Status.PENDING)

        decide_approval(approval, approve=True, decided_by=None, note="ok")
        result = engine.resume()
        run.refresh_from_db()

        self.assertEqual(result.status, Run.Status.SUCCEEDED)
        self.assertEqual(run.status, Run.Status.SUCCEEDED)
        self.assertEqual((run.workspace_path() / "hello.txt").read_text(encoding="utf-8"), "hello from the agent")
        self.assertTrue(Artifact.objects.filter(run=run, relative_path="hello.txt").exists())
        self.assertEqual(run.steps.get(index=1).status, Step.Status.DONE)
        self.assertTrue(run.result)

        # everything survives a reload from the database
        reloaded = Run.objects.get(pk=run.pk)
        self.assertEqual(reloaded.status, Run.Status.SUCCEEDED)
        self.assertEqual(reloaded.steps.get(index=1).status, Step.Status.DONE)

    @override_settings(DEBUG=True, ON_VERCEL=False, AI_ALLOW_LOCAL_SUBPROCESS_TOOLS=True)
    def test_self_correction_retries_after_a_failure(self) -> None:
        run = self.make_run("Run a python script that prints the answer")
        backend = ScriptedBackend([
            plan_json([{
                "title": "Compute the answer",
                "agent": "coding",
                "tool": "python",
                "input": "print the answer",
                "acceptance": "",
            }]),
            action_json(tool="python", args={"code": "import sys\nprint('about to fail')\nsys.exit(2)"}),
            json.dumps({"ok": False, "feedback": "the script exited 2; print 42 and exit 0"}),
            action_json(tool="python", args={"code": "print(42)"}),
        ])
        engine = RunEngine(run, backend)

        self.assertEqual(engine.start().status, Run.Status.AWAITING_APPROVAL)
        first = Approval.objects.filter(run=run).latest("id")
        decide_approval(first, approve=True, decided_by=None)

        result = engine.resume()  # runs failing script, critic diagnoses, model fixes it, pauses again
        run.refresh_from_db()
        self.assertEqual(result.status, Run.Status.AWAITING_APPROVAL)

        second = Approval.objects.filter(run=run, status=Approval.Status.PENDING).latest("id")
        decide_approval(second, approve=True, decided_by=None)
        try:
            result = engine.resume()
        except Exception as exc:  # noqa: BLE001 - surface tool state for diagnosis
            details = "\n".join(
                f"{call.tool} {call.status} args={call.args} err={call.error!r} out={(call.result or '')[:120]!r}"
                for call in ToolCall.objects.filter(step__run=run)
            )
            self.fail(f"resume failed: {exc}\ntool calls:\n{details}")
        run.refresh_from_db()

        self.assertEqual(result.status, Run.Status.SUCCEEDED)
        step = run.steps.get(index=1)
        self.assertEqual(step.status, Step.Status.DONE)
        self.assertEqual(step.retries, 1)
        self.assertEqual(step.tool_calls.count(), 2)
        self.assertIn("42", step.output)

    @override_settings(DEBUG=False, ON_VERCEL=True, AI_ALLOW_LOCAL_SUBPROCESS_TOOLS=True)
    def test_saved_approval_cannot_enable_a_disabled_tool(self):
        for tool in ("python", "shell", "http_fetch"):
            with (
                self.subTest(tool=tool),
                patch("apps.agents.tools.subprocess.run") as launch,
                patch("apps.agents.tools.socket.getaddrinfo") as resolve,
            ):
                run = self.make_run()
                step = Step.objects.create(run=run, index=1, title="Saved step", agent_slug="coding")
                call = ToolCall.objects.create(step=step, tool=tool, args={}, status=ToolCall.Status.PENDING)
                Approval.objects.create(run=run, tool_call=call, status=Approval.Status.APPROVED)
                result = RunEngine(run, ScriptedBackend([])).resume()
                self.assertEqual(result.status, Run.Status.FAILED)
                call.refresh_from_db()
                self.assertEqual(call.status, ToolCall.Status.REJECTED)
                self.assertIn("disabled", call.error)
                launch.assert_not_called()
                resolve.assert_not_called()

    def test_rejected_approval_makes_the_agent_choose_another_path(self) -> None:
        run = self.make_run("Explain the policy without writing files")
        backend = ScriptedBackend([
            plan_json([{
                "title": "Try to write a file",
                "agent": "coding",
                "tool": "write_file",
                "input": "write secret.txt",
                "acceptance": "",
            }]),
            action_json(tool="write_file", args={"path": "secret.txt", "content": "should not exist"}),
            action_json(final="Skipped file creation because it was not approved."),
        ])
        engine = RunEngine(run, backend)
        self.assertEqual(engine.start().status, Run.Status.AWAITING_APPROVAL)

        approval = Approval.objects.get(run=run)
        decide_approval(approval, approve=False, decided_by=None, note="not needed")
        result = engine.resume()
        run.refresh_from_db()

        self.assertEqual(result.status, Run.Status.SUCCEEDED)
        self.assertFalse((run.workspace_path() / "secret.txt").exists())
        self.assertEqual(ToolCall.objects.get(step__run=run).status, ToolCall.Status.REJECTED)
        self.assertIn("Skipped file creation", run.result)

    def test_plan_falls_back_when_model_output_is_not_json(self) -> None:
        backend = ScriptedBackend(default="I am not JSON at all.")
        plan, _ = Planner(backend, max_steps=3).plan("Write a python script that prints hi")
        self.assertIsInstance(plan, PlanResult)
        self.assertEqual(plan.source, "fallback")
        self.assertGreaterEqual(len(plan.steps), 1)
        self.assertTrue(all(step.agent for step in plan.steps))

    def test_model_garbage_does_not_crash_the_engine(self) -> None:
        run = self.make_run("Do something")
        backend = ScriptedBackend([
            plan_json([{"title": "Step one", "agent": "orchestrator", "tool": "", "input": "x", "acceptance": ""}]),
        ], default="nonsense reply that is not JSON")
        result = RunEngine(run, backend).start()
        run.refresh_from_db()
        self.assertEqual(result.status, Run.Status.FAILED)
        self.assertEqual(run.steps.get(index=1).status, Step.Status.FAILED)

    def test_reply_with_empty_tool_uses_the_repair_attempt(self):
        run = self.make_run("Answer with the sum of eight and six")
        backend = ScriptedBackend([
            plan_json([{"title": "Answer directly", "agent": "orchestrator", "tool": "", "input": run.objective}]),
            action_json(thought="No tool needed", tool="", args={}),
            action_json(final="The answer is 14."),
        ])
        result = RunEngine(run, backend).start()
        self.assertEqual(result.status, Run.Status.SUCCEEDED)
        self.assertIn("14", result.result)
        self.assertFalse(ToolCall.objects.filter(step__run=run).exists())

    @override_settings(
        ON_VERCEL=True,
        AI_DEFAULT_BACKEND="openai_compatible",
        AI_DEFAULT_MODEL="qwen2.5-1.5b-instruct-q4_k_m",
        AI_EMBEDDING_BACKEND="hashing",
    )
    def test_hosted_knowledge_tool_runs_without_a_writable_workspace(self):
        unusable_root = scratch_dir("ai-engine-root-") / "regular-file"
        unusable_root.touch()
        with override_settings(AI_WORKSPACE_ROOT=unusable_root):
            run = self.make_run("Look up relevant notes and answer")
            backend = ScriptedBackend([
                plan_json([{"title": "Find notes", "agent": "research", "tool": "knowledge_search"}]),
                action_json(tool="knowledge_search", args={"query": "math notes"}),
            ])
            result = RunEngine(run, backend).start()
        self.assertEqual(result.status, Run.Status.SUCCEEDED)
        self.assertEqual(ToolCall.objects.get(step__run=run).status, ToolCall.Status.SUCCEEDED)
