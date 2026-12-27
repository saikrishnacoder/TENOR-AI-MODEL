import io
import json
from smtplib import SMTPAuthenticationError
from unittest.mock import patch
from urllib.error import HTTPError

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import SimpleTestCase, override_settings

from scripts.check_mini_health import check_health


@override_settings(EMAIL_HOST="smtp.gmail.com", EMAIL_RECOVERY_ENABLED=True)
class AccountEmailCheckTests(SimpleTestCase):
    @patch("apps.core.management.commands.check_account_email.get_connection")
    def test_checks_authentication_without_sending(self, connect):
        backend = connect.return_value
        backend.open.return_value = True
        output = io.StringIO()

        call_command("check_account_email", stdout=output)

        connect.assert_called_once_with(fail_silently=False)
        backend.open.assert_called_once_with()
        backend.close.assert_called_once_with()
        backend.send_messages.assert_not_called()
        self.assertIn("SMTP authentication succeeded", output.getvalue())

    @patch("apps.core.management.commands.check_account_email.get_connection")
    def test_authentication_failure_reports_code_without_raw_provider_text(self, connect):
        backend = connect.return_value
        backend.open.side_effect = SMTPAuthenticationError(535, b"unredacted provider diagnostic")

        with self.assertRaisesMessage(CommandError, "SMTP 535: authentication rejected") as error:
            call_command("check_account_email")

        self.assertNotIn("unredacted provider diagnostic", str(error.exception))
        backend.close.assert_called_once_with()
        backend.send_messages.assert_not_called()


class MiniHealthTests(SimpleTestCase):
    url = "https://dashboard.example.com/api/health/"

    @patch("scripts.check_mini_health.urlopen")
    def test_monitor_requires_ready_inference_even_when_the_dashboard_returns_200(self, request):
        for state, inference_ready in [("ready", True), ("local_only", None), ("not_checked", None)]:
            with self.subTest(state=state):
                payload = {"database": "ok", "inference_status": state, "inference_ready": inference_ready}
                response = io.BytesIO(json.dumps(payload).encode())
                response.getcode = lambda: 200
                request.return_value = response
                healthy, message = check_health(self.url)
                self.assertEqual(healthy, state == "ready")
                self.assertIn(f"Mini {state}", message)

    @patch("scripts.check_mini_health.urlopen")
    def test_monitor_distinguishes_database_health_from_a_mini_outage(self, request):
        details = b'{"database":"ok","inference_status":"unavailable","inference_ready":false}'
        request.side_effect = HTTPError(self.url, 503, "Unavailable", {}, io.BytesIO(details))
        healthy, message = check_health(self.url)
        self.assertFalse(healthy)
        self.assertEqual(message, "HTTP 503, database ready, Mini unavailable")
