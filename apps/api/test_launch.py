"""Production guardrails should hold for direct API requests and queued jobs."""
from __future__ import annotations

import json
from unittest.mock import patch

import httpx

from django.contrib.auth.models import User
from django.core.management import call_command
from django.core.management.base import CommandError
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from apps.agents.models import Approval, Run
from apps.core.inference import backend_for, config_for
from apps.evaluation.models import EvalSuite
from apps.registry.models import ModelArtifact
from apps.training.models import Dataset, TrainingJob
from apps.training.services import import_jsonl, reviewed_training_data
from apps.training.tasks import run_training_job
from inference.base import InferenceError


@override_settings(
    AI_ENFORCE_MODEL_POLICY=True,
    AI_DEFAULT_MODEL="qwen2.5-1.5b-instruct-q4_k_m",
    AI_DEFAULT_BACKEND="openai_compatible",
    AI_OPENAI_COMPAT_URL="https://inference.example.org/v1",
    AI_OPENAI_COMPAT_KEY="test-credential-only",
)
class LaunchTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("operator")
        self.api = APIClient()
        self.api.force_authenticate(self.user)

    def test_policy_rejects_unreviewed_models_backend_overrides_and_fake_metadata(self):
        self.assertEqual(config_for().model, "qwen2.5-1.5b-instruct-q4_k_m")
        for override in ({"model": "/tmp/other"}, {"model": "Llama"}, {"backend": "scripted"}):
            with self.assertRaises(InferenceError):
                config_for(**override)
            response = self.api.post("/api/runs/", {"objective": "Review the report", **override})
            self.assertEqual(response.status_code, 400)
        item = ModelArtifact.objects.create(
            slug="unreviewed", name="Other", hf_repo="other/base", family="Custom",
            license="apache-2.0", commercial_use=True,
        )
        path = f"/api/models/{item.slug}/"
        self.assertEqual(self.api.post(path + "activate/").status_code, 403)
        self.assertEqual(self.api.patch(path, {"is_default": True}, format="json").status_code, 403)

    def test_health_checks_mini_without_sending_a_prompt(self):
        model = "qwen2.5-1.5b-instruct-q4_k_m"
        remote = httpx.Response(
            200, json={"data": [{"id": model}]}, request=httpx.Request("GET", "https://inference.example.org/v1/models"),
        )
        with patch("inference.backends.openai_compat.httpx.get", return_value=remote) as probe:
            health = self.api.get("/api/health/")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["inference_ready"])
        self.assertIn("no-store", health["Cache-Control"])
        probe.assert_called_once_with(
            "https://inference.example.org/v1/models", headers={"Authorization": "Bearer test-credential-only"}, timeout=2.0,
        )

    def test_health_reports_mini_unavailable_when_upstream_is_unreachable_or_model_is_missing(self):
        upstream = "https://inference.example.org/v1/models"
        responses = [
            httpx.ConnectError("private upstream details"),
            httpx.Response(200, json={"data": []}, request=httpx.Request("GET", upstream)),
        ]
        with patch("inference.backends.openai_compat.httpx.get", side_effect=responses):
            for _ in responses:
                health = self.api.get("/api/health/")
                self.assertEqual(health.status_code, 503)
                self.assertEqual(health.json()["database"], "ok")
                self.assertTrue(health.json()["inference_configured"])
                self.assertFalse(health.json()["inference_ready"])
                self.assertEqual(health.json()["inference_status"], "unavailable")
                self.assertNotIn("private upstream details", str(health.json()))

    @override_settings(AI_LOCAL_ONLY=True)
    def test_local_only_never_queues_or_forwards_prompts(self):
        health = self.api.get("/api/health/").json()
        self.assertTrue(health["local_only"])
        self.assertFalse(health["inference_configured"])
        self.assertEqual(health["status"], "ok")
        self.client.force_login(self.user)
        home = self.client.get("/")
        self.assertContains(home, "Open local Studio")
        self.assertNotContains(home, "Run autonomously")
        with self.assertRaises(InferenceError):
            backend_for()
        with patch("apps.api.views.execute_run_task.delay") as queued:
            response = self.api.post("/api/runs/", {"objective": "Explain this report"})
            self.assertEqual(response.status_code, 503)
            queued.assert_not_called()

    @override_settings(ON_VERCEL=True, AI_OPENAI_COMPAT_URL="http://insecure.example.org")
    def test_hosted_backend_will_not_send_key_to_http_or_claim_readiness(self):
        with self.assertRaises(InferenceError):
            backend_for()
        health = self.api.get("/api/health/").json()
        self.assertFalse(health["inference_configured"])
        self.assertEqual(health["status"], "degraded")
        with self.assertRaises(CommandError) as caught:
            call_command("check_launch")
        self.assertNotIn("test-credential-only", str(caught.exception))

    @override_settings(AI_LOCAL_ONLY=True)
    def test_local_only_blocks_pending_work_and_allows_dataset_validation(self):
        self.client.force_login(self.user)
        run = Run.objects.create(
            objective="Review a document", status=Run.Status.AWAITING_APPROVAL, created_by=self.user,
        )
        approval = Approval.objects.create(run=run, reason="Continue?")
        with patch("apps.api.views.resume_run_task.delay") as resume:
            self.assertEqual(self.api.post(f"/api/runs/{run.pk}/resume/").status_code, 503)
            path = f"/approvals/{approval.pk}/decide/"
            self.assertEqual(self.api.post("/api" + path, {"approve": True}).status_code, 503)
            self.assertEqual(self.client.post(path, {"decision": "approve"}).status_code, 302)
            resume.assert_not_called()
        approval.refresh_from_db()
        self.assertEqual(approval.status, Approval.Status.PENDING)
        suite = EvalSuite.objects.create(name="Local checks")
        self.assertEqual(self.api.post(f"/api/eval-suites/{suite.pk}/run/").status_code, 403)
        dataset = Dataset.objects.create(name="Examples", created_by=self.user)
        import_jsonl(dataset, json.dumps({"instruction": "Review this.", "output": "Reviewed."}))
        job = {"dataset": dataset.pk, "name": "Local only", "method": "lora"}
        self.assertEqual(self.api.post("/api/training-jobs/", job, format="json").status_code, 400)
        self.assertFalse(TrainingJob.objects.exists())
        job["method"] = "dry_run"
        response = self.api.post("/api/training-jobs/", job, format="json")
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["status"], "succeeded")
        self.assertContains(self.client.get("/training/"), "Validate configuration")

    def test_rights_tied_to_owner_rows_and_worker_execution(self):
        dataset = Dataset.objects.create(name="Support data", created_by=self.user)
        raw = json.dumps({"instruction": "Add two integers", "output": "Use the plus sign."})
        import_jsonl(dataset, raw, validation_ratio=0)
        rights = f"/api/datasets/{dataset.pk}/rights/"
        claim = {
            "confirmed": True, "source": "Operator examples", "license": "Owned",
            "content_sha256": dataset.content_sha256,
        }
        job = {"dataset": dataset.pk, "method": "lora", "name": "Review", "launch": False}
        self.assertEqual(self.api.post("/api/training-jobs/", job, format="json").status_code, 400)
        self.assertFalse(TrainingJob.objects.exists())
        self.api.force_authenticate(User.objects.create_user("another"))
        self.assertEqual(self.api.post(rights, claim, format="json").status_code, 404)
        path = f"/api/datasets/{dataset.pk}/"
        self.assertEqual(self.api.post(path + "import_jsonl/", {"jsonl": raw}).status_code, 404)
        self.assertEqual(self.api.delete(path).status_code, 404)
        self.api.force_authenticate(self.user)
        stale = {**claim, "content_sha256": "0" * 64}
        self.assertEqual(self.api.post(rights, stale, format="json").status_code, 400)
        granted = self.api.post(rights, claim, format="json")
        self.assertEqual(granted.status_code, 200)
        self.assertEqual(granted.json()["rights_confirmed_by"], self.user.pk)
        row_ids = list(dataset.records.values_list("pk", flat=True))
        for body in ({"jsonl": "not a record"}, {"file": SimpleUploadedFile("bad.jsonl", b"\xff")}):
            self.assertEqual(self.api.post(path + "import_jsonl/", body).status_code, 400)
            dataset.refresh_from_db()
            self.assertEqual(list(dataset.records.values_list("pk", flat=True)), row_ids)
            self.assertEqual(dataset.rights_digest, claim["content_sha256"])
            self.assertEqual(dataset.rights_confirmed_by_id, self.user.pk)
        for override in ({"base_model_name": "other/base"}, {"hyperparameters": {"base_model": "other"}}):
            denied = self.api.post("/api/training-jobs/", {**job, **override}, format="json")
            self.assertEqual(denied.status_code, 400)
        response = self.api.post("/api/training-jobs/", job, format="json")
        self.assertEqual(response.status_code, 201, response.content)
        queued = TrainingJob.objects.get()
        self.assertEqual(json.loads(reviewed_training_data(queued)), {**json.loads(raw), "input": ""})
        self.api.post(rights, {"confirmed": False}, format="json")
        with patch("apps.training.tasks.subprocess.run") as process:
            self.assertEqual(run_training_job(queued.pk)["status"], "failed")
            process.assert_not_called()
        self.api.post(rights, claim, format="json")
        import_jsonl(dataset, raw, validation_ratio=0)
        dataset.refresh_from_db()
        self.assertIsNone(dataset.rights_confirmed_at)
        with self.assertRaises(ValueError):
            reviewed_training_data(queued)
