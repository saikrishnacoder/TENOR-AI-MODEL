"""Password submission controls shared by each web entry point."""
from datetime import timedelta
from unittest.mock import patch

from django.contrib.auth.models import User
from django.db import DatabaseError
from django.test import Client, TestCase, override_settings
from django.utils import timezone

from apps.core.login_limits import ACTION, PRUNE_BATCH
from apps.core.models import AuditEvent

LOGIN = "/accounts/login/"
API_LOGIN = "/api/auth/login/"
ADMIN_LOGIN = "/admin/login/"


@override_settings(LOGIN_ACCOUNT_LIMIT=2, LOGIN_CLIENT_LIMIT=3, LOGIN_WINDOW_SECONDS=300)
class LoginLimitTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("operator", password="correct-password")
        self.attempts = AuditEvent.objects.filter(action=ACTION)

    def post(self, path=LOGIN, username="operator", password="invalid-password", **headers):
        return Client().post(path, {"username": username, "password": password}, **headers)

    def test_account_limit_spans_routes_and_clients_and_expires(self):
        self.assertEqual(self.post(ADMIN_LOGIN, " OPERATOR ").status_code, 200)
        self.assertEqual(self.post(API_LOGIN, "ｏperator").status_code, 200)
        with patch("django.contrib.auth.forms.authenticate") as authenticate:
            for path in (LOGIN, API_LOGIN, ADMIN_LOGIN):
                blocked = self.post(path, password="correct-password", REMOTE_ADDR="192.0.2.17")
                self.assertContains(blocked, "Too many sign-in attempts", status_code=429)
                self.assertEqual(blocked["Retry-After"], "300")
                self.assertIn("no-store", blocked["Cache-Control"])
                self.assertNotIn("correct-password", blocked.content.decode())
            authenticate.assert_not_called()
        self.assertEqual(self.attempts.count(), 2)
        self.attempts.update(created_at=timezone.now() - timedelta(seconds=301))
        self.assertRedirects(self.post(password="correct-password"), "/", fetch_redirect_response=False)

    def test_client_limit_spans_usernames_and_ignores_untrusted_forwarding(self):
        for name in ("unknown1", "unknown2", "unknown3"):
            self.assertEqual(self.post(username=name).status_code, 200)
        self.assertEqual(self.post(
            HTTP_X_FORWARDED_FOR="198.51.100.5", HTTP_X_VERCEL_FORWARDED_FOR="198.51.100.5",
        ).status_code, 429)
        self.assertEqual(self.post(REMOTE_ADDR="192.0.2.3").status_code, 200)

    @override_settings(ON_VERCEL=True, DATABASE_URL="postgresql://db.example.org/tenor")
    def test_vercel_source_groups_ipv6_addresses_by_network(self):
        for index in range(3):
            self.post(username=f"unknown{index}", HTTP_X_VERCEL_FORWARDED_FOR=f"2001:db8::{index}")
        self.assertEqual(self.post(HTTP_X_VERCEL_FORWARDED_FOR="2001:db8::4").status_code, 429)
        self.assertEqual(self.post(HTTP_X_VERCEL_FORWARDED_FOR="2001:db8:1::4").status_code, 200)

    def test_only_pseudonymous_keys_are_stored(self):
        self.post(REMOTE_ADDR="192.0.2.3")
        row = self.attempts.get()
        self.assertIsNone(row.actor_id)
        self.assertRegex(row.target, "^[0-9a-f]{64}$")
        self.assertEqual(list(row.payload), ["client"])
        self.assertRegex(row.payload["client"], "^[0-9a-f]{64}$")
        self.assertNotEqual(row.target, row.payload["client"])

    def test_cleanup_is_bounded_and_preserves_other_events_and_live_limits(self):
        AuditEvent.objects.bulk_create([AuditEvent(action=ACTION) for _ in range(PRUNE_BATCH + 1)])
        other = AuditEvent.objects.create(action="tool.approved")
        cutoff = timezone.now() - timedelta(seconds=301)
        AuditEvent.objects.all().update(created_at=cutoff)
        self.post()
        self.assertEqual(self.attempts.filter(created_at=cutoff).count(), 1)
        self.post()
        self.assertEqual(self.attempts.count(), 2)
        self.assertTrue(AuditEvent.objects.filter(pk=other.pk).exists())
        self.assertEqual(self.post().status_code, 429)

    def test_form_get_and_csrf_failures_dont_consume_budget(self):
        browser = Client(enforce_csrf_checks=True)
        for path in (LOGIN, API_LOGIN, ADMIN_LOGIN):
            self.assertEqual(browser.get(path).status_code, 200)
            denied = browser.post(path, {"username": "operator", "password": "wrong"})
            self.assertEqual(denied.status_code, 403)
        self.assertFalse(self.attempts.exists())

    @override_settings(ON_VERCEL=True, DATABASE_URL="")
    def test_all_password_forms_fail_closed_without_persistent_storage(self):
        for path in (LOGIN, API_LOGIN, ADMIN_LOGIN):
            self.assertNotContains(self.client.get(path), 'type="password"')
            self.assertEqual(self.post(path).status_code, 503)
        self.assertFalse(self.attempts.exists())

    def test_limiter_database_errors_do_not_expose_details_or_check_passwords(self):
        with (
            patch("apps.core.login_limits._reserve", side_effect=DatabaseError("internal error")),
            patch("django.contrib.auth.forms.authenticate") as authenticate,
        ):
            response = self.post(password="correct-password")
            self.assertContains(response, "Sign-in is unavailable", status_code=503)
            self.assertNotIn("internal error", response.content.decode())
            authenticate.assert_not_called()

    def test_session_survives_new_request_and_is_invalid_after_logout(self):
        response = self.client.post(LOGIN + "?next=https://example.org/", {
            "username": self.user.username, "password": "correct-password",
        })
        self.assertRedirects(response, "/", fetch_redirect_response=False)
        other = Client()
        other.cookies.update(self.client.cookies)
        self.assertContains(other.get("/"), "Signed in as operator")
        self.assertEqual(self.client.post("/accounts/logout/").status_code, 200)
        self.assertEqual(other.get("/").status_code, 302)
