from unittest.mock import Mock, patch

from django.contrib.auth.models import User
from django.test import Client, TestCase, override_settings

from apps.agents.models import Run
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
