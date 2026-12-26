from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier
from unittest.mock import Mock, patch

from django.contrib.auth.models import User
from django.db import DatabaseError, connection
from django.test import Client, TestCase, TransactionTestCase, override_settings
from django.utils import timezone

from apps.agents.models import Run
from apps.core.chat_limits import CHAT_ACTION, reserve_chat
from apps.core.models import AuditEvent
from inference.base import Generation, InferenceError, InferenceRateLimited


@override_settings(AI_ENFORCE_MODEL_POLICY=False, AI_DEFAULT_BACKEND="scripted", AI_LOCAL_ONLY=False)
class DirectChatTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("chat-user")
        self.client.force_login(self.user)

    def test_multi_turn_chat_sends_no_agent_runs_and_can_be_cleared(self):
        backend = Mock()
        backend.generate.side_effect = [Generation("12"), Generation("<p>It was 12.</p>")]
        with patch("apps.dashboard.chat.backend_for", return_value=backend):
            self.assertRedirects(self.client.post("/chat/", {"prompt": "What is 7 plus 5?"}), "/chat/")
            self.assertRedirects(self.client.post("/chat/", {"prompt": "What was the result?"}), "/chat/")
        first = backend.generate.call_args_list[0].args[0]
        second = backend.generate.call_args_list[1].args[0]
        self.assertEqual([m.role for m in first], ["system", "user"])
        self.assertEqual([m.role for m in second], ["system", "user", "assistant", "user"])
        self.assertEqual(second[2].content, "12")
        self.assertFalse(Run.objects.exists())
        page = self.client.get("/chat/")
        self.assertContains(page, "&lt;p&gt;It was 12.&lt;/p&gt;")
        self.assertIn("no-store", page["Cache-Control"])
        other = Client()
        other.force_login(User.objects.create_user("second-chat-user"))
        self.assertNotContains(other.get("/chat/"), "What is 7 plus 5?")
        self.assertEqual(self.client.get("/chat/clear/").status_code, 405)
        self.assertRedirects(self.client.post("/chat/clear/"), "/chat/")
        self.assertNotContains(self.client.get("/chat/"), "What is 7 plus 5?")

    def test_auth_csrf_and_input_validation(self):
        anon = Client(enforce_csrf_checks=True)
        self.assertRedirects(anon.get("/chat/"), "/accounts/login/?next=/chat/")
        anon.force_login(self.user)
        with patch("apps.dashboard.chat.backend_for") as backend:
            self.assertEqual(anon.post("/chat/", {"prompt": "No CSRF"}).status_code, 403)
            self.assertEqual(self.client.post("/chat/", {"prompt": "x" * 1201}).status_code, 400)
        backend.assert_not_called()

    def test_unavailable_or_busy_preserves_draft_and_does_not_save_a_turn(self):
        backend = Mock()
        backend.generate.side_effect = [InferenceError("private URL"), InferenceRateLimited(15)]
        with patch("apps.dashboard.chat.backend_for", return_value=backend):
            offline = self.client.post("/chat/", {"prompt": "Keep this draft"})
            busy = self.client.post("/chat/", {"prompt": "Keep this draft"})
        self.assertContains(offline, "Keep this draft", status_code=503)
        self.assertNotContains(offline, "private URL", status_code=503)
        self.assertContains(busy, "Chat is busy", status_code=429)
        self.assertEqual(busy["Retry-After"], "15")
        self.assertNotContains(self.client.get("/chat/"), "Keep this draft")

    @override_settings(AI_LOCAL_ONLY=True)
    def test_local_only_cannot_dispatch_hosted_chat(self):
        with patch("apps.dashboard.chat.backend_for") as backend:
            response = self.client.post("/chat/", {"prompt": "Should stay local"})
        self.assertContains(response, "Open local Studio", status_code=503)
        backend.assert_not_called()

    @override_settings(CHAT_ACCOUNT_LIMIT=1, CHAT_ACCOUNT_WINDOW_SECONDS=60)
    def test_chat_limit_is_shared_across_sessions_and_releases_on_expiry(self):
        same_account = Client()
        same_account.force_login(self.user)
        different_account = Client()
        different_account.force_login(User.objects.create_user("separate-account"))

        backend = Mock()
        backend.generate.return_value = Generation("Done")
        with patch("apps.dashboard.chat.backend_for", return_value=backend):
            self.assertEqual(self.client.post("/chat/", {"prompt": "First"}).status_code, 302)
            limited = same_account.post("/chat/", {"prompt": "Keep this draft"})
            self.assertContains(limited, "account has reached its chat limit", status_code=429)
            self.assertContains(limited, "Keep this draft", status_code=429)
            self.assertIn(int(limited["Retry-After"]), range(1, 61))
            self.assertEqual(AuditEvent.objects.filter(action=CHAT_ACTION, actor=self.user).count(), 1)
            self.assertEqual(backend.generate.call_count, 1)
            self.assertEqual(different_account.post("/chat/", {"prompt": "Different account"}).status_code, 302)

            AuditEvent.objects.filter(action=CHAT_ACTION, actor=self.user).update(
                created_at=timezone.now() - timedelta(seconds=61),
            )
            self.assertEqual(same_account.post("/chat/", {"prompt": "Allowed again"}).status_code, 302)
        self.assertEqual(backend.generate.call_count, 3)

    def test_chat_stops_before_inference_when_quota_storage_fails(self):
        with (
            patch("apps.dashboard.chat.reserve_chat", side_effect=DatabaseError("database detail")),
            patch("apps.dashboard.chat.backend_for") as backend,
        ):
            response = self.client.post("/chat/", {"prompt": "Keep this draft"})
        self.assertContains(response, "Chat is temporarily unavailable", status_code=503)
        self.assertContains(response, "Keep this draft", status_code=503)
        self.assertNotContains(response, "database detail", status_code=503)
        backend.assert_not_called()


@override_settings(CHAT_ACCOUNT_LIMIT=2, CHAT_ACCOUNT_WINDOW_SECONDS=60)
class ChatBudgetConcurrencyTests(TransactionTestCase):
    def test_parallel_postgres_requests_cannot_exceed_one_accounts_budget(self):
        if connection.vendor != "postgresql":
            self.skipTest("Uses PostgreSQL row locking across concurrent connections")
        user = User.objects.create_user("concurrent-chat-account")
        start = Barrier(4, timeout=10)

        def reserve():
            try:
                start.wait()
                return reserve_chat(user.pk)
            finally:
                connection.close()

        with ThreadPoolExecutor(max_workers=4) as workers:
            results = list(workers.map(lambda _: reserve(), range(4)))
        self.assertEqual(results.count(None), 2)
        self.assertEqual(AuditEvent.objects.filter(action=CHAT_ACTION, actor=user).count(), 2)
