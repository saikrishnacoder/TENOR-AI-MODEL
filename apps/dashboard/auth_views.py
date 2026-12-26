from __future__ import annotations

import hmac
import logging

from django import forms
from django.conf import settings
from django.contrib.auth.forms import PasswordChangeForm, PasswordResetForm, SetPasswordForm, UserCreationForm
from django.contrib.auth.models import User
from django.contrib.auth.views import PasswordResetView
from django.core import signing
from django.core.mail import send_mail
from django.db import ProgrammingError, transaction
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils.cache import add_never_cache_headers
from django.utils.crypto import salted_hmac
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from apps.core.models import AuditEvent

logger = logging.getLogger(__name__)
EMAIL_VERIFICATION_SALT = "tenor.accounts.email-verification.v1"
EMAIL_VERIFICATION_MAX_AGE = 60 * 60 * 24
EMAIL_VERIFIED_ACTION = "auth.email_verified"


def email_is_verified(user: User) -> bool:
    return bool(user.email) and AuditEvent.objects.filter(
        actor=user, action=EMAIL_VERIFIED_ACTION, target__iexact=user.email,
    ).exists()


def awaiting_first_activation(user: User) -> bool:
    return (
        not user.is_active
        and user.last_login is None
        and not (user.is_staff or user.is_superuser)
        and not AuditEvent.objects.filter(actor=user, action=EMAIL_VERIFIED_ACTION).exists()
    )


def verification_token(user: User) -> str:
    email_digest = salted_hmac("tenor.accounts.email", user.email.casefold()).hexdigest()
    return signing.dumps(
        {"user_id": user.pk, "email_digest": email_digest, "activate": not user.is_active},
        salt=EMAIL_VERIFICATION_SALT,
    )


def send_verification_email(request, user: User) -> bool:
    token = verification_token(user)
    url = request.build_absolute_uri(reverse("account_verify", kwargs={"token": token}))
    try:
        return bool(send_mail(
            "Verify your TENOR AI email address",
            "Confirm your email address to finish setting up TENOR AI:\n\n"
            f"{url}\n\nThis link expires in 24 hours. If you did not request this, ignore this email.",
            settings.DEFAULT_FROM_EMAIL,
            [user.email],
            fail_silently=False,
        ))
    except Exception:
        logger.exception("Could not send email verification")
        return False


class PublicSignupForm(UserCreationForm):
    email = forms.EmailField(max_length=254)

    class Meta(UserCreationForm.Meta):
        model = User
        fields = ("username", "email")

    def clean_email(self):
        email = self.cleaned_data["email"].strip()
        if User.objects.filter(email__iexact=email).exists():
            raise forms.ValidationError("This email already has an account. Sign in or reset its password.")
        return email


class VerificationEmailForm(forms.Form):
    email = forms.EmailField(max_length=254, label="Email address")


class VerifiedPasswordResetForm(PasswordResetForm):
    def get_users(self, email):
        return (user for user in super().get_users(email) if email_is_verified(user))


class SavePasswordOnlyMixin:
    def save(self, commit=True):
        user = super().save(commit=False)
        if commit:
            user.save(update_fields=["password"])
        return user


class AccountSetPasswordForm(SavePasswordOnlyMixin, SetPasswordForm):
    pass


class AccountPasswordChangeForm(SavePasswordOnlyMixin, PasswordChangeForm):
    pass


@never_cache
@require_http_methods(["GET", "POST"])
def account_create(request):
    if request.user.is_authenticated:
        return redirect("dashboard:overview")

    form = PublicSignupForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        if not settings.EMAIL_RECOVERY_ENABLED:
            return render(request, "registration/signup.html", {
                "form": form, "signup_email_unavailable": True,
            }, status=503)
        user = form.save(commit=False)
        user.is_active = False
        try:
            user.save()
        except ProgrammingError as exc:
            if getattr(exc.__cause__, "sqlstate", None) != "42501":
                raise
            logger.exception("The runtime database role lacks permission to register an account")
            return render(request, "registration/signup.html", {
                "form": form, "signup_unavailable": True,
            }, status=503)
        if not send_verification_email(request, user):
            response = render(request, "registration/signup.html", {
                "form": form, "signup_email_failed": True,
            }, status=503)
            return response
        return render(request, "registration/verification_sent.html", {"email": user.email})

    return render(request, "registration/signup.html", {"form": form})


@never_cache
@require_http_methods(["GET", "POST"])
def verification_resend(request):
    form = VerificationEmailForm(request.POST or None)
    sent = False
    failed = False
    if request.method == "POST" and form.is_valid():
        if not settings.EMAIL_RECOVERY_ENABLED:
            failed = True
        else:
            email = form.cleaned_data["email"].strip()
            user = User.objects.filter(email__iexact=email).first()
            if user and (user.is_active or awaiting_first_activation(user)) and not email_is_verified(user):
                send_verification_email(request, user)
            sent = True
    return render(request, "registration/verification_resend.html", {
        "form": form, "verification_sent": sent, "email_unavailable": failed,
    }, status=503 if failed else 200)


def verification_user(token: str, *, for_update=False) -> User | None:
    try:
        payload = signing.loads(token, salt=EMAIL_VERIFICATION_SALT, max_age=EMAIL_VERIFICATION_MAX_AGE)
        users = User.objects.select_for_update() if for_update else User.objects
        user = users.get(pk=payload["user_id"])
        current_digest = salted_hmac("tenor.accounts.email", user.email.casefold()).hexdigest()
        if not hmac.compare_digest(payload["email_digest"], current_digest):
            return None
        # Older pending signup links omit the purpose. They still require a first activation.
        if not user.is_active and (
            payload.get("activate", True) is not True or not awaiting_first_activation(user)
        ):
            return None
        return user
    except (signing.BadSignature, KeyError, TypeError, ValueError, User.DoesNotExist):
        return None


@never_cache
@require_http_methods(["GET", "POST"])
def account_verify(request, token: str):
    verified = False
    if request.method == "POST":
        with transaction.atomic():
            user = verification_user(token, for_update=True)
            if user is not None:
                if not user.is_active:
                    user.is_active = True
                    user.save(update_fields=["is_active"])
                if not email_is_verified(user):
                    AuditEvent.objects.create(actor=user, action=EMAIL_VERIFIED_ACTION, target=user.email)
                verified = True
    else:
        user = verification_user(token)
    return render(request, "registration/email_verified.html", {
        "verified": verified, "valid_token": user is not None,
    })


class ConfiguredPasswordResetView(PasswordResetView):
    template_name = "registration/password_reset_form.html"
    email_template_name = "registration/password_reset_email.txt"
    subject_template_name = "registration/password_reset_subject.txt"
    form_class = VerifiedPasswordResetForm
    success_url = "/accounts/password_reset/done/"

    def dispatch(self, request, *args, **kwargs):
        if not settings.EMAIL_RECOVERY_ENABLED:
            response = render(request, self.template_name, {"email_unavailable": True}, status=503)
            add_never_cache_headers(response)
            return response
        return super().dispatch(request, *args, **kwargs)
