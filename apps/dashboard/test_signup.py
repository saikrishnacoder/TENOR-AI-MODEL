from django.contrib.auth.models import User
from django.test import TestCase, override_settings


@override_settings(ACCOUNT_SIGNUP_INVITE_CODE="test-invitation-code")
class AccountCreationTests(TestCase):
    def post_signup(self, **overrides):
        data = {
            "username": "new-operator",
            "password1": "Secure-example-284!",
            "password2": "Secure-example-284!",
            "invite_code": "test-invitation-code",
        }
        data.update(overrides)
        return self.client.post("/accounts/create/", data)

    def test_valid_invite_creates_account_and_signs_in(self):
        response = self.post_signup()

        self.assertRedirects(response, "/", fetch_redirect_response=False)
        self.assertTrue(User.objects.filter(username="new-operator").exists())
        self.assertContains(self.client.get("/"), "Signed in as new-operator")

    def test_invalid_invite_does_not_create_account(self):
        response = self.post_signup(invite_code="wrong-code")

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "That invitation code is invalid.")
        self.assertFalse(User.objects.filter(username="new-operator").exists())

    @override_settings(ACCOUNT_SIGNUP_INVITE_CODE="")
    def test_signup_is_closed_without_an_invitation_secret(self):
        response = self.client.get("/accounts/create/")

        self.assertContains(response, "Account creation is currently closed.")
