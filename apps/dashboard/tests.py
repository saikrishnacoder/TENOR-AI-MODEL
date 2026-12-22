"""Dashboard smoke tests: every page renders for a signed-in operator."""
from __future__ import annotations

from django.contrib.auth.models import User
from django.test import TestCase, override_settings

from apps.agents.models import Run
from apps.evaluation.models import EvalSuite
from apps.registry.models import ModelArtifact
from apps.training.models import Dataset


@override_settings(AI_EMBEDDING_BACKEND="hashing")
class DashboardTests(TestCase):
    def setUp(self) -> None:
        self.user = User.objects.create_user(username="operator", password="s3cret-pass-123")
        self.client.force_login(self.user)
        Run.objects.create(objective="Prepare a short report", backend="scripted", model="scripted")
        Dataset.objects.create(name="smoke-dataset")
        EvalSuite.objects.create(name="smoke-suite")
        ModelArtifact.objects.create(name="Smoke model", slug="smoke-model", parameter_count=500_000_000)

    def test_all_pages_render(self) -> None:
        for url in ["/", "/runs/", "/agents/", "/models/", "/knowledge/", "/memory/", "/training/", "/evals/", "/settings/"]:
            response = self.client.get(url)
            self.assertEqual(response.status_code, 200, f"{url} returned {response.status_code}")

    def test_run_detail_shows_plan_and_timeline(self) -> None:
        run = Run.objects.first()
        response = self.client.get(f"/runs/{run.pk}/")
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Live timeline")
        self.assertContains(response, run.objective)

    def test_anonymous_is_redirected_to_login(self) -> None:
        self.client.logout()
        response = self.client.get("/")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response["Location"])
