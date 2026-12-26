import io
import json
from unittest.mock import patch
from urllib.error import HTTPError

from django.test import SimpleTestCase

from scripts.check_mini_health import check_health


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
