"""Dashboard smoke tests: every page renders for a signed-in operator."""
from __future__ import annotations

import importlib.util
import os
import sys
from unittest.mock import patch

from asgiref.testing import ApplicationCommunicator
from django.conf import settings
from django.contrib.auth.models import User
from django.core.exceptions import ImproperlyConfigured
from django.test import SimpleTestCase, TestCase, override_settings

from apps.agents.models import Run
from apps.evaluation.models import EvalSuite
from apps.registry.models import ModelArtifact
from apps.training.models import Dataset


class DeploymentTests(SimpleTestCase):
    def load_settings(self, **env):
        spec = importlib.util.spec_from_file_location("deployment_settings", settings.BASE_DIR / "aiplatform/settings.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, env, clear=True):
            spec.loader.exec_module(module)
        return vars(module)

    def test_vercel_accepts_project_hosts_and_rejects_unrelated_hosts(self):
        config = self.load_settings(
            VERCEL_ENV="production",
            DJANGO_SECRET_KEY="test-key",
            DJANGO_DEBUG="true",
            DJANGO_ALLOWED_HOSTS="studio.example.com",
            VERCEL_PROJECT_PRODUCTION_URL="project.vercel.app",
            VERCEL_BRANCH_URL="project-main.vercel.app",
            VERCEL_URL="project-build.vercel.app",
        )
        self.assertFalse(config["DEBUG"])
        self.assertFalse(config["AI_ALLOW_SCRIPTED"])
        self.assertTrue(config["SESSION_COOKIE_SECURE"])
        self.assertTrue(config["CSRF_COOKIE_SECURE"])
        self.assertEqual(config["SECRET_KEY"], "test-key")
        self.assertEqual(config["DATABASES"]["default"]["ENGINE"], "django.db.backends.dummy")
        hosts = ["studio.example.com", "project.vercel.app", "project-main.vercel.app", "project-build.vercel.app"]
        self.assertCountEqual(config["ALLOWED_HOSTS"], hosts)
        with self.settings(ALLOWED_HOSTS=config["ALLOWED_HOSTS"], DEBUG=False):
            for host in hosts:
                response = self.client.get("/", HTTP_HOST=host, secure=True)
                self.assertRedirects(response, "/accounts/login/?next=/", fetch_redirect_response=False)
            with self.assertLogs("django.security.DisallowedHost", level="ERROR"):
                response = self.client.get("/", HTTP_HOST="unrelated.vercel.app", secure=True)
            self.assertNotContains(response, "Traceback", status_code=400)

    def test_vercel_requires_shared_key_except_for_static_collection(self):
        with self.assertRaisesRegex(ImproperlyConfigured, "DJANGO_SECRET_KEY"):
            self.load_settings(VERCEL="1")
        for argv in (["manage.py"], ["manage.py", "collectstatic", "--noinput"]):
            with patch.object(sys, "argv", argv):
                self.assertTrue(self.load_settings(VERCEL="1")["SECRET_KEY"])

    @override_settings(ON_VERCEL=True, DATABASE_URL="")
    def test_without_hosted_database_login_does_not_accept_credentials(self):
        response = self.client.get("/accounts/login/")
        self.assertContains(response, "Sign-in is unavailable")
        self.assertContains(response, "Third-party notices")
        self.assertNotContains(response, 'type="password"')
        self.assertEqual(self.client.post("/accounts/login/").status_code, 503)

    @override_settings(ON_VERCEL=True, DATABASE_URL="postgresql://db.example.com/tenor")
    def test_configured_database_enables_the_django_login_form(self):
        response = self.client.get("/accounts/login/")
        self.assertContains(response, 'type="password"')
        self.assertNotContains(response, "Sign-in is unavailable")

    def test_gmail_app_password_strips_pasted_whitespace(self):
        config = self.load_settings(
            EMAIL_BACKEND="django.core.mail.backends.smtp.EmailBackend",
            EMAIL_HOST="smtp.gmail.com",
            EMAIL_HOST_USER="operator@example.com",
            EMAIL_HOST_PASSWORD="abcd efgh\u00a0ijkl\t mnop\r\n",
            EMAIL_USE_SSL="true",
        )
        self.assertTrue(config["EMAIL_RECOVERY_ENABLED"])
        self.assertEqual(config["EMAIL_HOST_PASSWORD"], "abcdefghijklmnop")
        self.assertEqual(config["EMAIL_PORT"], 465)

    def test_gmail_requires_one_secure_smtp_mode(self):
        for tls, ssl, enabled in [("false", "false", False), ("true", "true", False), ("true", "false", True)]:
            with self.subTest(tls=tls, ssl=ssl):
                config = self.load_settings(
                    EMAIL_BACKEND="django.core.mail.backends.smtp.EmailBackend",
                    EMAIL_HOST="smtp.gmail.com",
                    EMAIL_HOST_USER="operator@example.com",
                    EMAIL_HOST_PASSWORD="abcdefghijklmnop",
                    EMAIL_USE_TLS=tls,
                    EMAIL_USE_SSL=ssl,
                )
                self.assertEqual(config["EMAIL_RECOVERY_ENABLED"], enabled)

    async def test_asgi_rejects_websocket_connections(self):
        from aiplatform.asgi import application

        connection = ApplicationCommunicator(application, {"type": "websocket"})
        await connection.send_input({"type": "websocket.connect"})
        self.assertEqual(await connection.receive_output(), {"type": "websocket.close", "code": 1008})
        await connection.wait()


@override_settings(AI_EMBEDDING_BACKEND="hashing")
class DashboardTests(TestCase):
    def setUp(self) -> None:
        self.user = User.objects.create_user(username="operator", password="s3cret-pass-123")
        self.client.force_login(self.user)
        Run.objects.create(objective="Prepare a short report", backend="scripted", model="scripted", created_by=self.user)
        Dataset.objects.create(name="smoke-dataset")
        EvalSuite.objects.create(name="smoke-suite")
        ModelArtifact.objects.create(name="Smoke model", slug="smoke-model", parameter_count=500_000_000)

    def test_dashboard_and_api_responses_are_private(self):
        for path in ["/", "/settings/", "/api/runs/", "/api/memory/", "/api/knowledge/", "/api/datasets/"]:
            with self.subTest(path=path):
                response = self.client.get(path, HTTP_ACCEPT="application/json" if path.startswith("/api/") else "text/html")
                self.assertEqual(response.status_code, 200)
                self.assertIn("private", response["Cache-Control"])
                self.assertIn("no-store", response["Cache-Control"])
                self.assertNotIn("public", response["Cache-Control"])
        page = self.client.get("/")
        self.assertIn("frame-ancestors 'none'", page["Content-Security-Policy"])
        self.assertIn("script-src 'self'", page["Content-Security-Policy-Report-Only"])

    def test_active_run_page_uses_authenticated_event_polling(self):
        run = Run.objects.get(created_by=self.user)
        event = run.record_event("run_created")
        response = self.client.get(f"/runs/{run.pk}/")
        self.assertContains(response, f'data-events-url="/api/runs/{run.pk}/events/"')
        self.assertContains(response, f'data-last-event-id="{event.pk}"')
        self.assertContains(response, "run-events.js")

    def test_all_pages_render(self) -> None:
        for url in ["/", "/runs/", "/agents/", "/models/", "/knowledge/", "/memory/", "/training/", "/settings/"]:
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

    def test_regular_account_cannot_open_operator_evaluations(self) -> None:
        suite = EvalSuite.objects.get()
        for method, path in [(self.client.get, "/evals/"), (self.client.post, f"/evals/{suite.pk}/run/")]:
            self.assertContains(method(path), "Dashboard evaluations require a staff account.", status_code=403)
        self.client.logout()
        self.assertRedirects(self.client.get("/evals/"), "/accounts/login/?next=/evals/", fetch_redirect_response=False)

    def test_model_catalog_keeps_row_headers_and_regular_accounts_read_only(self):
        ModelArtifact.objects.create(
            name="Reviewed example",
            slug="reviewed-example",
            hf_repo="Qwen/Qwen2.5-1.5B-Instruct",
            license="apache-2.0",
            license_url="https://example.com/license",
            commercial_use=True,
        )
        page = self.client.get("/models/")
        self.assertContains(page, 'role="region" aria-label="Model catalog" tabindex="0"')
        self.assertContains(page, '<th scope="row">')
        self.assertContains(page, 'aria-label="Apache 2.0 terms for Reviewed example"')
        self.assertContains(page, 'href="#main-content"')
        self.assertNotContains(page, "/api/models/reviewed-example/activate/")

    @override_settings(AI_ENFORCE_MODEL_POLICY=True, AI_LOCAL_ONLY=False)
    def test_staff_can_mark_a_reviewed_registry_default_and_open_evaluations(self):
        staff = User.objects.create_user(username="staff-operator", is_staff=True)
        self.client.force_login(staff)
        ModelArtifact.objects.create(
            name="Reviewed example", slug="reviewed-example", hf_repo="Qwen/Qwen2.5-1.5B-Instruct",
            license="apache-2.0", commercial_use=True,
        )
        ModelArtifact.objects.create(
            name="Unreviewed example", slug="unreviewed-example", hf_repo="example/unreviewed",
            license="apache-2.0", commercial_use=True,
        )
        page = self.client.get("/models/")
        self.assertContains(page, "/api/models/reviewed-example/activate/")
        self.assertNotContains(page, "/api/models/unreviewed-example/activate/")
        self.assertContains(self.client.get("/evals/"), "Staff accounts can run benchmark suites.")
        with self.settings(AI_LOCAL_ONLY=True):
            self.assertNotContains(self.client.get("/models/"), "/api/models/reviewed-example/activate/")
            self.assertContains(self.client.get("/runs/"), "Start new tasks in Mini Studio")
            self.assertContains(self.client.get("/training/"), "import your approved dataset into Mini Studio")
            self.assertContains(self.client.get("/evals/"), "Run evaluations in Mini Studio on the model host.")
