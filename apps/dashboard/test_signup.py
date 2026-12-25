from django.contrib.auth.models import User
from django.core import mail
from django.test import TestCase, override_settings

from apps.core.models import AuditEvent

@override_settings(
    EMAIL_RECOVERY_ENABLED=True,
    EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
    DEFAULT_FROM_EMAIL="TENOR AI <noreply@example.com>",
)
class AccountCreationTests(TestCase):
    def post_signup(self, **overrides):
        data = {
            "username": "new-operator",
            "password1": "Secure-example-284!",
            "password2": "Secure-example-284!",
            "email": "new-operator@example.com",
        }
        data.update(overrides)
        return self.client.post("/accounts/create/", data)

    def test_public_registration_requires_email_verification_before_login(self):
        response = self.post_signup()

        self.assertContains(response, "Check your email")
        user = User.objects.get(username="new-operator")
        self.assertFalse(user.is_active)
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ["new-operator@example.com"])
        self.assertFalse(self.client.get("/").wsgi_request.user.is_authenticated)

    def test_verification_link_activates_account_and_records_verified_email(self):
        self.post_signup()
        link = next(line for line in mail.outbox[0].body.splitlines() if "/accounts/verify/" in line)

        preview = self.client.get(link)
        self.assertContains(preview, "Confirm your email address")
        self.assertFalse(User.objects.get(username="new-operator").is_active)
        response = self.client.post(preview.request["PATH_INFO"])

        self.assertContains(response, "Email verified")
        user = User.objects.get(username="new-operator")
        self.assertTrue(user.is_active)
        self.assertTrue(AuditEvent.objects.filter(actor=user, action="auth.email_verified").exists())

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


@override_settings(EMAIL_RECOVERY_ENABLED=False)
class PasswordRecoveryUnavailableTests(TestCase):
    def test_recovery_does_not_claim_to_send_without_email_provider(self):
        response = self.client.post("/accounts/password_reset/", {"email": "nobody@example.com"})

        self.assertContains(response, "Password recovery email is not configured", status_code=503)
