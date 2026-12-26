"""REST API tests: auth boundary, run lifecycle, approvals, datasets, health."""
from __future__ import annotations

import json
import uuid
from unittest import mock

from django.contrib.auth.models import User
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from inference.backends.fake import ScriptedBackend
from inference.base import InferenceError

from apps.agents.models import Approval, Artifact, Run
from apps.core.testing import scratch_dir
from apps.training.models import Dataset, TrainingJob

WORKSPACE = scratch_dir("ai-api-")


def plan_json() -> str:
    return json.dumps({"steps": [{
        "title": "Write output file",
        "agent": "coding",
        "tool": "write_file",
        "input": "write out.txt",
        "acceptance": "file exists",
    }]})


@override_settings(AI_WORKSPACE_ROOT=WORKSPACE, AI_ALLOW_SCRIPTED=True)
class ApiTests(TestCase):
    def setUp(self) -> None:
        self.user = User.objects.create_user(username="engineer", password="s3cret-pass-123")
        self.client = APIClient()
        self.client.force_authenticate(self.user)

    def test_model_outage_returns_a_failed_run_and_retry_message(self):
        with mock.patch("apps.agents.services.backend_for") as backend:
            backend.return_value.generate.side_effect = InferenceError("internal provider details")
            response = self.client.post("/api/runs/", {"objective": "Answer this question"}, format="json")
        self.assertEqual(response.status_code, 503)
        run = Run.objects.get(pk=response.json()["id"])
        self.assertEqual(run.status, Run.Status.FAILED)
        self.assertIsNotNone(run.finished_at)
        self.assertIn("Mini is online", response.json()["detail"])
        self.assertNotIn("internal provider details", str(response.json()))

    def test_health_is_public_and_reports_backend(self) -> None:
        response = APIClient().get("/api/health/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertIn("backend", response.json())

    def test_runs_require_authentication(self) -> None:
        response = APIClient().get("/api/runs/")
        self.assertIn(response.status_code, (401, 403))

    def test_run_event_polling_keeps_owner_scope_and_private_cache_headers(self):
        run = Run.objects.create(
            objective="Check the run timeline", backend="scripted", model="scripted", created_by=self.user,
        )
        first = run.record_event("run_created")
        latest = run.record_event("plan_ready")
        path = f"/api/runs/{run.pk}/events/"

        self.assertEqual(APIClient().get(path).status_code, 401)
        other_user = User.objects.create_user(username="other-operator")
        other = APIClient()
        other.force_authenticate(other_user)
        self.assertEqual(other.get(path, {"after": first.pk}).status_code, 404)
        response = self.client.get(path, {"after": first.pk})
        self.assertEqual(response.status_code, 200)
        self.assertEqual([event["id"] for event in response.json()], [latest.pk])
        self.assertIn("private", response["Cache-Control"])
        self.assertIn("no-store", response["Cache-Control"])
        self.assertEqual(self.client.get(path, {"after": latest.pk}).json(), [])
        self.assertEqual(self.client.get(path, {"after": "invalid"}).status_code, 400)

    def test_run_lifecycle_with_approval(self) -> None:
        backend = ScriptedBackend([
            plan_json(),
            json.dumps({"tool": "write_file", "args": {"path": "out.txt", "content": "api produced this"}}),
        ])
        with mock.patch("apps.agents.services.backend_for", return_value=backend):
            created = self.client.post("/api/runs/", {"objective": "Write the out.txt deliverable", "backend": "scripted"}, format="json")
            self.assertEqual(created.status_code, 201, created.content)
            run_id = created.json()["id"]
            self.assertEqual(created.json()["status"], Run.Status.AWAITING_APPROVAL)

            approvals = self.client.get("/api/approvals/?run=" + str(run_id))
            self.assertEqual(approvals.status_code, 200)
            approval = Approval.objects.get(run_id=run_id)

            decided = self.client.post(f"/api/approvals/{approval.pk}/decide/", {"approve": True, "note": "ship it"}, format="json")
            self.assertEqual(decided.status_code, 200, decided.content)
            self.assertEqual(decided.json()["status"], Approval.Status.APPROVED)

        run = Run.objects.get(pk=run_id)
        self.assertEqual(run.status, Run.Status.SUCCEEDED)
        self.assertEqual((run.workspace_path() / "out.txt").read_text(encoding="utf-8"), "api produced this")
        self.assertTrue(Artifact.objects.filter(run=run).exists())

        detail = self.client.get(f"/api/runs/{run_id}/")
        body = detail.json()
        self.assertEqual(body["status"], Run.Status.SUCCEEDED)
        self.assertEqual(len(body["steps"]), 1)
        self.assertTrue(body["steps"][0]["tool_calls"])
        self.assertIn("total_tokens", body)

    def test_knowledge_ingest_and_search(self) -> None:
        created = self.client.post(
            "/api/knowledge/",
            {"title": "API tokens", "content": "Tokens are stored hashed and rotated quarterly. " * 3},
            format="json",
        )
        self.assertEqual(created.status_code, 201, created.content)
        self.assertGreater(created.json()["chunk_count"], 0)
        found = self.client.get("/api/knowledge/search/?q=tokens")
        self.assertEqual(found.status_code, 200)
        self.assertTrue(found.json())

    def test_dataset_import_and_dry_run_job(self) -> None:
        dataset = Dataset.objects.create(name="api-dataset", created_by=self.user)
        payload = "\n".join(json.dumps(row) for row in [
            {"instruction": "Explain caching", "output": "Caching stores computed results for reuse."},
            {"instruction": "Explain queues", "output": "Queues decouple producers from consumers."},
        ])
        imported = self.client.post(f"/api/datasets/{dataset.pk}/import_jsonl/", {"jsonl": payload}, format="json")
        self.assertEqual(imported.status_code, 200, imported.content)
        self.assertEqual(imported.json()["report"]["accepted"], 2)

        job = self.client.post("/api/training-jobs/", {
            "name": "api dry run",
            "dataset": dataset.pk,
            "method": TrainingJob.Method.DRY_RUN,
        }, format="json")
        self.assertEqual(job.status_code, 201, job.content)
        self.assertEqual(job.json()["status"], TrainingJob.Status.SUCCEEDED)

    def test_validation_rejects_short_objective(self) -> None:
        response = self.client.post("/api/runs/", {"objective": "hi"}, format="json")
        self.assertEqual(response.status_code, 400)

    def test_deciding_an_approval_twice_conflicts(self) -> None:
        backend = ScriptedBackend([
            plan_json(),
            json.dumps({"tool": "write_file", "args": {"path": "out.txt", "content": "once"}}),
        ])
        with mock.patch("apps.agents.services.backend_for", return_value=backend):
            created = self.client.post(
                "/api/runs/", {"objective": "Write the out.txt deliverable", "backend": "scripted"}, format="json"
            )
            self.assertEqual(created.status_code, 201, created.content)
            approval = Approval.objects.get(run_id=created.json()["id"])

            first = self.client.post(f"/api/approvals/{approval.pk}/decide/", {"approve": True}, format="json")
            self.assertEqual(first.status_code, 200, first.content)

            second = self.client.post(f"/api/approvals/{approval.pk}/decide/", {"approve": False}, format="json")
            self.assertEqual(second.status_code, 409, second.content)
            self.assertEqual(second.json()["detail"], "approval already decided")

        approval.refresh_from_db()
        self.assertEqual(approval.status, Approval.Status.APPROVED)
        run = Run.objects.get(pk=approval.run_id)
        self.assertEqual(run.status, Run.Status.SUCCEEDED)
        self.assertEqual((run.workspace_path() / "out.txt").read_text(encoding="utf-8"), "once")

    def test_resume_conflicts_when_run_is_not_waiting(self) -> None:
        run = Run.objects.create(
            objective="Already finished task", status=Run.Status.SUCCEEDED, created_by=self.user,
        )
        response = self.client.post(f"/api/runs/{run.pk}/resume/", {}, format="json")
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"], "run is succeeded, not awaiting approval")

    def test_unknown_run_and_approval_are_not_found(self) -> None:
        missing = uuid.uuid4()
        self.assertEqual(self.client.get(f"/api/runs/{missing}/").status_code, 404)
        self.assertEqual(self.client.post(f"/api/runs/{missing}/resume/", {}, format="json").status_code, 404)
        self.assertEqual(
            self.client.post(f"/api/approvals/{uuid.uuid4()}/decide/", {"approve": True}, format="json").status_code,
            404,
        )

    def test_scripted_backend_can_be_disabled(self) -> None:
        with override_settings(AI_ALLOW_SCRIPTED=False):
            response = self.client.post("/api/runs/", {"objective": "Write something useful", "backend": "scripted"}, format="json")
        self.assertEqual(response.status_code, 400)
