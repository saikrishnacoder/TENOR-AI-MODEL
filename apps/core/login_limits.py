"""Share a rolling login budget across the dashboard, API browser and admin."""
from __future__ import annotations

from datetime import timedelta
from ipaddress import ip_address, ip_network

from django import forms
from django.conf import settings
from django.contrib.auth.forms import UsernameField
from django.db import DatabaseError, connection, transaction
from django.db.models import Count, Q
from django.shortcuts import render
from django.utils import timezone
from django.utils.cache import add_never_cache_headers
from django.utils.crypto import salted_hmac
from django.utils.deprecation import MiddlewareMixin

from .models import AuditEvent

ACTION = "auth.login_submission"
SIGNUP_ACTION = "auth.signup_submission"
PASSWORD_RESET_ACTION = "auth.password_reset_submission"
PRUNE_BATCH = 100


def _client(request) -> str:
    # Only the Vercel runtime supplies a trusted, platform-overwritten header.
    address = request.META.get("REMOTE_ADDR", "")
    if settings.ON_VERCEL:
        address = request.headers.get("X-Vercel-Forwarded-For", address)
    try:
        ip = ip_address(address)
    except ValueError:
        return "unknown"
    if ip.version == 4:
        return str(ip)
    return str(ip.ipv4_mapped or ip_network((ip, 64), strict=False))


def _digest(kind: str, value: str) -> str:
    return salted_hmac(f"tenor.login.{kind}", value, algorithm="sha256").hexdigest()


@transaction.atomic
def _reserve(account: str, client: str, action: str = ACTION) -> bool:
    # Serialize overlapping budgets across PostgreSQL workers, always in the
    # same order. Release the locks before Django does password hashing.
    if connection.vendor == "postgresql":
        with connection.cursor() as cursor:
            for digest in sorted((account, client)):
                cursor.execute("SELECT pg_advisory_xact_lock(%s)", [int(digest[:15], 16)])

    # Insert first so SQLite also holds its write lock during the count.
    # Roll back rejected submissions so retries never extend a lockout.
    AuditEvent.objects.create(action=action, target=account, payload={"client": client})
    cutoff = timezone.now() - timedelta(seconds=settings.LOGIN_WINDOW_SECONDS)
    counts = AuditEvent.objects.filter(action=action, created_at__gte=cutoff).aggregate(
        account=Count("pk", filter=Q(target=account)),
        client=Count("pk", filter=Q(payload__client=client)),
    )
    limits = {
        ACTION: (settings.LOGIN_ACCOUNT_LIMIT, settings.LOGIN_CLIENT_LIMIT),
        SIGNUP_ACTION: (settings.SIGNUP_ACCOUNT_LIMIT, settings.SIGNUP_CLIENT_LIMIT),
        PASSWORD_RESET_ACTION: (settings.PASSWORD_RESET_ACCOUNT_LIMIT, settings.PASSWORD_RESET_CLIENT_LIMIT),
    }
    account_limit, client_limit = limits[action]
    if counts["account"] > account_limit or counts["client"] > client_limit:
        transaction.set_rollback(True)
        return False

    # No scheduled job is required on the serverless host. Bound the work on
    # each accepted submission and never remove unrelated security events.
    expired = AuditEvent.objects.filter(
        action=action, created_at__lt=cutoff,
    ).order_by("created_at").values("pk")[:PRUNE_BATCH]
    AuditEvent.objects.filter(pk__in=expired).delete()
    return True


def _unavailable(request, action: str = ACTION):
    template = {
        ACTION: "registration/login.html",
        SIGNUP_ACTION: "registration/signup.html",
        PASSWORD_RESET_ACTION: "registration/password_reset_form.html",
    }[action]
    message = {
        ACTION: "sign_in_unavailable",
        SIGNUP_ACTION: "signup_unavailable",
        PASSWORD_RESET_ACTION: "email_unavailable",
    }[action]
    response = render(
        request, template, {message: True},
        status=503 if request.method == "POST" else 200,
    )
    add_never_cache_headers(response)
    return response


class LoginLimitMiddleware(MiddlewareMixin):
    """Run after CSRF validation and before any password has been checked."""

    def process_view(self, request, view_func, view_args, view_kwargs):
        route_fields = {
            "login": (ACTION, "username", "password", "username"),
            "account_create": (SIGNUP_ACTION, "username", "password1", "username"),
            "verification_resend": (SIGNUP_ACTION, "email", "email", "email"),
            "password_reset": (PASSWORD_RESET_ACTION, "email", "email", "email"),
        }
        route = route_fields.get(request.resolver_match.url_name)
        if route is None:
            return None
        action, identity_field, credential_field, identity_type = route
        if settings.ON_VERCEL and not settings.DATABASE_URL:
            return _unavailable(request, action)
        if request.method != "POST":
            return None
        request.sensitive_post_parameters = "__ALL__"
        raw_identity = request.POST.get(identity_field)
        try:
            identity = (
                forms.EmailField(max_length=254).to_python(raw_identity)
                if identity_type == "email"
                else UsernameField(max_length=150).to_python(raw_identity)
            )
        except forms.ValidationError:
            return None
        credential = request.POST.get(credential_field)
        if action == PASSWORD_RESET_ACTION:
            credential = raw_identity
        if not identity or not credential:
            return None
        account = _digest("account", identity.casefold())
        client = _digest("client", _client(request))
        try:
            if _reserve(account, client, action):
                return None
        except DatabaseError:
            return _unavailable(request, action)
        template = {
            ACTION: "registration/login.html",
            SIGNUP_ACTION: "registration/signup.html",
            PASSWORD_RESET_ACTION: "registration/password_reset_form.html",
        }[action]
        context = {
            ACTION: {"sign_in_limited": True},
            SIGNUP_ACTION: {"signup_limited": True},
            PASSWORD_RESET_ACTION: {"email_limited": True},
        }[action]
        response = render(request, template, context, status=429)
        response["Retry-After"] = str(settings.LOGIN_WINDOW_SECONDS)
        add_never_cache_headers(response)
        return response
