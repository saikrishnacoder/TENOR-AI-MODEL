from __future__ import annotations

import hmac
import logging
from smtplib import SMTPAuthenticationError

from django import forms
from django.conf import settings
from django.contrib.auth.forms import PasswordChangeForm, PasswordResetForm, SetPasswordForm, UsernameField
from django.contrib.auth.models import User
from django.contrib.auth.views import PasswordResetView
from django.core import signing
from django.core.mail import send_mail
from django.db import IntegrityError, ProgrammingError, transaction
from django.db.models import Value
from django.db.models.functions import Lower, Trim
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils.cache import add_never_cache_headers
from django.utils.crypto import salted_hmac
from django.views.decorators.cache import never_cache
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_http_methods

from apps.core.models import AuditEvent

logger = logging.getLogger(__name__)
EMAIL_VERIFICATION_SALT = "tenor.accounts.email-verification.v1"
EMAIL_VERIFICATION_MAX_AGE = 60 * 60 * 24
EMAIL_VERIFIED_ACTION = "auth.email_verified"
EMAIL_IN_USE = "An account already uses this email. Sign in or request a new verification link."


def accounts_with_email(email: str):
    return User.objects.alias(email_key=Lower(Trim("email"))).filter(email_key=Lower(Value(email.strip())))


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
            f"{url}\n\nFor a new account, use this link to choose your password. "
            "The link expires in 24 hours. If you did not request it, ignore this email.",
            settings.DEFAULT_FROM_EMAIL,
            [user.email],
            fail_silently=False,
        ))
    except SMTPAuthenticationError as exc:
        logger.error("Account verification SMTP authentication rejected (code %d)", exc.smtp_code)
        return False
    except Exception:
        logger.exception("Could not send email verification")
        return False


class PublicSignupForm(forms.ModelForm):
    email = forms.EmailField(max_length=254)

    class Meta:
        model = User
        fields = ("username", "email")
        field_classes = {"username": UsernameField}

    def clean_username(self):
        username = self.cleaned_data["username"]
        if User.objects.filter(username__iexact=username).exists():
            raise self.instance.unique_error_message(User, ("username",))
        return username

    def clean_email(self):
        email = self.cleaned_data["email"].strip()
        if accounts_with_email(email).exists():
            raise forms.ValidationError(EMAIL_IN_USE)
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
        user.set_unusable_password()
        try:
            with transaction.atomic():
                user.save()
        except IntegrityError:
            # Another request can claim the email after form validation.
            if accounts_with_email(user.email).exists():
                form.add_error("email", EMAIL_IN_USE)
            elif User.objects.filter(username__iexact=user.username).exists():
                form.add_error("username", user.unique_error_message(User, ("username",)))
            else:
                raise
            return render(request, "registration/signup.html", {"form": form})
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
            user = accounts_with_email(form.cleaned_data["email"]).first()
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
        # Legacy links without a purpose can only be used for first activation.
        requires_activation = not user.is_active
        if payload.get("activate", True) is not requires_activation:
            return None
        if requires_activation and not awaiting_first_activation(user):
            return None
        return user
    except (signing.BadSignature, KeyError, TypeError, ValueError, User.DoesNotExist):
        return None


@never_cache
@sensitive_post_parameters("new_password1", "new_password2")
@require_http_methods(["GET", "POST"])
@transaction.atomic
def account_verify(request, token: str):
    posting = request.method == "POST"
    user = verification_user(token, for_update=posting)
    password_form = SetPasswordForm(user, request.POST if posting else None) if user and not user.is_active else None
    verified = bool(user and posting and (password_form is None or password_form.is_valid()))
    if verified:
        if password_form is not None:
            user = password_form.save(commit=False)
            user.is_active = True
            user.save(update_fields=["password", "is_active"])
        if not email_is_verified(user):
            AuditEvent.objects.create(actor=user, action=EMAIL_VERIFIED_ACTION, target=user.email)
    return render(request, "registration/email_verified.html", {
        "verified": verified, "valid_token": user is not None, "password_form": password_form,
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
