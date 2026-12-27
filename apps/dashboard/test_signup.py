from smtplib import SMTPAuthenticationError
from unittest.mock import patch

from django.contrib.auth.models import User
from django.core import mail
from django.db import IntegrityError, transaction
from django.test import TestCase, override_settings

from apps.core.models import AuditEvent
from apps.dashboard.auth_views import verification_token

@override_settings(
    EMAIL_RECOVERY_ENABLED=True,
    EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
    DEFAULT_FROM_EMAIL="TENOR AI <noreply@example.com>",
)
class AccountCreationTests(TestCase):
    owner_password = "Owner-secure-password-495!"

    def post_signup(self, **overrides):
        data = {
            "username": "new-operator",
            "email": "new-operator@example.com",
        }
        data.update(overrides)
        return self.client.post("/accounts/create/", data)

    def activate(self, path, password=None):
        password = password or self.owner_password
        return self.client.post(path, {"new_password1": password, "new_password2": password})

    def test_public_registration_requires_email_verification_before_login(self):
        signup = self.client.get("/accounts/create/")
        self.assertNotContains(signup, 'type="password"')
        response = self.post_signup()

        self.assertContains(response, "Check your email")
        self.assertIn("no-store", response["Cache-Control"])
        user = User.objects.get(username="new-operator")
        self.assertFalse(user.is_active)
        self.assertFalse(user.has_usable_password())
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ["new-operator@example.com"])
        self.assertFalse(self.client.get("/").wsgi_request.user.is_authenticated)

    def test_verification_link_activates_account_and_records_verified_email(self):
        supplied_at_signup = "Ignored-signup-password-284!"
        self.post_signup(password1=supplied_at_signup, password2=supplied_at_signup)
        link = next(line for line in mail.outbox[0].body.splitlines() if "/accounts/verify/" in line)

        preview = self.client.get(link)
        self.assertContains(preview, "Choose your password")
        path = preview.request["PATH_INFO"]
        self.assertContains(self.client.post(path), "This field is required")
        user = User.objects.get(username="new-operator")
        self.assertFalse(user.is_active)
        self.assertFalse(user.has_usable_password())
        response = self.activate(path)

        self.assertContains(response, "Email verified")
        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertFalse(self.client.login(username=user.username, password=supplied_at_signup))
        self.assertTrue(self.client.login(username=user.username, password=self.owner_password))
        self.assertTrue(AuditEvent.objects.filter(actor=user, action="auth.email_verified").exists())

    def test_legacy_pending_account_replaces_its_original_password(self):
        original = "Legacy-signup-password-284!"
        user = User.objects.create_user("legacy", "legacy@example.com", original, is_active=False)
        self.client.post("/accounts/verify/", {"email": user.email})
        link = next(line for line in mail.outbox[0].body.splitlines() if "/accounts/verify/" in line)
        self.assertContains(self.activate(link), "Email verified")
        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertFalse(user.check_password(original))
        self.assertTrue(user.check_password(self.owner_password))

    def test_duplicate_email_is_rejected_by_the_form_and_database(self):
        self.post_signup()
        response = self.post_signup(username="another-user", email=" NEW-OPERATOR@EXAMPLE.COM ")
        self.assertContains(response, "An account already uses this email")
        self.assertEqual(len(mail.outbox), 1)
        with self.assertRaises(IntegrityError), transaction.atomic():
            User.objects.create(username="direct-duplicate", email=" NEW-OPERATOR@EXAMPLE.COM ")
        User.objects.create(username="no-email")
        User.objects.create(username="another-no-email")

    def test_duplicate_claim_after_form_validation_returns_a_form_error(self):
        self.post_signup()
        with patch("apps.dashboard.auth_views.PublicSignupForm.clean_email", return_value="NEW-OPERATOR@EXAMPLE.COM"):
            response = self.post_signup(username="concurrent-user")
        self.assertContains(response, "An account already uses this email")
        self.assertFalse(User.objects.filter(username="concurrent-user").exists())
        self.assertEqual(len(mail.outbox), 1)

    def test_unverified_signup_cannot_receive_password_reset(self):
        self.post_signup()
        user = User.objects.get(username="new-operator")
        mail.outbox.clear()

        self.client.post("/accounts/password_reset/", {"email": user.email})

        self.assertEqual(mail.outbox, [])

    def test_signup_requires_a_valid_email_address(self):
        response = self.post_signup(email="not-an-email")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Enter a valid email address.")
        self.assertFalse(User.objects.filter(username="new-operator").exists())

    def test_rejected_smtp_signin_leaves_signup_pending_and_logs_only_the_code(self):
        with (
            patch("apps.dashboard.auth_views.send_mail", side_effect=SMTPAuthenticationError(535, b"private details")),
            self.assertLogs("apps.dashboard.auth_views", level="ERROR") as messages,
        ):
            response = self.post_signup()

        self.assertContains(response, "could not send the verification email", status_code=503)
        self.assertNotContains(response, "private details", status_code=503)
        self.assertIn("code 535", messages.output[0])
        self.assertNotIn("private details", messages.output[0])
        self.assertFalse(User.objects.get(username="new-operator").is_active)

    def test_replayed_verification_link_cannot_unlock_a_disabled_account(self):
        self.post_signup()
        user = User.objects.get(username="new-operator")
        path = f"/accounts/verify/{verification_token(user)}/"
        self.assertContains(self.activate(path), "Email verified")
        self.assertContains(self.activate(path, "Attempted-second-password-284!"), "Verification link expired or invalid")
        user.refresh_from_db()
        self.assertTrue(user.check_password(self.owner_password))
        self.assertEqual(AuditEvent.objects.filter(actor=user, action="auth.email_verified").count(), 1)

        User.objects.filter(pk=user.pk).update(is_active=False)
        self.assertContains(self.client.post(path), "Verification link expired or invalid")
        user.refresh_from_db()
        self.assertFalse(user.is_active)

        mail.outbox.clear()
        self.client.post("/accounts/verify/", {"email": user.email})
        self.assertEqual(mail.outbox, [])

    def test_email_confirmation_for_an_active_user_cannot_unlock_it_later(self):
        user = User.objects.create_user("operator", "operator@example.com", "Secure-example-284!")
        path = f"/accounts/verify/{verification_token(user)}/"
        User.objects.filter(pk=user.pk).update(is_active=False)

        self.assertContains(self.client.post(path), "Verification link expired or invalid")
        user.refresh_from_db()
        self.assertFalse(user.is_active)

    def test_resend_hides_account_status_even_when_mail_delivery_fails(self):
        self.post_signup()
        with patch("apps.dashboard.auth_views.send_verification_email", return_value=False) as send:
            existing = self.client.post("/accounts/verify/", {"email": "new-operator@example.com"})
            unknown = self.client.post("/accounts/verify/", {"email": "unknown@example.com"})
        self.assertContains(existing, "If your account needs verification")
        self.assertContains(unknown, "If your account needs verification")
        send.assert_called_once()

    @override_settings(SIGNUP_ACCOUNT_LIMIT=1)
    def test_signup_and_resend_share_an_email_quota_with_the_correct_screen(self):
        self.post_signup()
        response = self.client.post("/accounts/verify/", {"email": "NEW-OPERATOR@example.com"})
        self.assertContains(response, "Too many verification requests", status_code=429)
        self.assertTemplateUsed(response, "registration/verification_resend.html")
        self.assertEqual(len(mail.outbox), 1)


@override_settings(
    EMAIL_RECOVERY_ENABLED=True,
    EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
    DEFAULT_FROM_EMAIL="TENOR AI <noreply@example.com>",
)
class PasswordRecoveryTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="recoverable", email="recoverable@example.com", password="old-password-283!",
        )
        AuditEvent.objects.create(actor=self.user, action="auth.email_verified", target=self.user.email)

    def test_reset_email_and_token_change_password(self):
        response = self.client.post(
            "/accounts/password_reset/", {"email": "recoverable@example.com"},
        )

        self.assertRedirects(response, "/accounts/password_reset/done/", fetch_redirect_response=False)
        self.assertEqual(len(mail.outbox), 1)
        reset_url = next(line for line in mail.outbox[0].body.splitlines() if "/accounts/reset/" in line)
        response = self.client.get(reset_url, follow=True)
        self.assertEqual(response.status_code, 200)
        post_url = response.request["PATH_INFO"]
        response = self.client.post(post_url, {
            "new_password1": "new-secure-password-495!",
            "new_password2": "new-secure-password-495!",
        })

        self.assertRedirects(response, "/accounts/reset/done/", fetch_redirect_response=False)
        self.user.refresh_from_db()
        self.assertTrue(self.user.check_password("new-secure-password-495!"))

    def test_new_address_must_be_verified_before_recovery(self):
        self.user.email = "replacement@example.com"
        self.user.save(update_fields=["email"])

        response = self.client.post("/accounts/password_reset/", {"email": self.user.email})
        self.assertRedirects(response, "/accounts/password_reset/done/", fetch_redirect_response=False)
        self.assertEqual(mail.outbox, [])

        self.client.post(f"/accounts/verify/{verification_token(self.user)}/")
        self.client.post("/accounts/password_reset/", {"email": self.user.email})
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, [self.user.email])


@override_settings(EMAIL_RECOVERY_ENABLED=False)
class PasswordRecoveryUnavailableTests(TestCase):
    def test_recovery_does_not_claim_to_send_without_email_provider(self):
        response = self.client.post("/accounts/password_reset/", {"email": "nobody@example.com"})

        self.assertContains(response, "Password recovery email is not configured", status_code=503)
