"""Share a rolling login budget across the dashboard, API browser and admin."""
from __future__ import annotations

from datetime import timedelta
from ipaddress import ip_address, ip_network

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
    if counts["account"] > settings.LOGIN_ACCOUNT_LIMIT or counts["client"] > settings.LOGIN_CLIENT_LIMIT:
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
    is_signup = action == SIGNUP_ACTION
    response = render(
        request,
        "registration/signup.html" if is_signup else "registration/login.html",
        {"signup_unavailable" if is_signup else "sign_in_unavailable": True},
        status=503 if request.method == "POST" else 200,
    )
    add_never_cache_headers(response)
    return response


class LoginLimitMiddleware(MiddlewareMixin):
    """Run after CSRF validation and before any password has been checked."""

    def process_view(self, request, view_func, view_args, view_kwargs):
        route_actions = {"login": ACTION, "account_create": SIGNUP_ACTION}
        action = route_actions.get(request.resolver_match.url_name)
        if action is None:
            return None
        if settings.ON_VERCEL and not settings.DATABASE_URL:
            return _unavailable(request, action)
        if request.method != "POST":
            return None
        request.sensitive_post_parameters = "__ALL__"
        # Mirror Django's form normalization, including its length guard.
        username = UsernameField(max_length=150).to_python(request.POST.get("username"))
        credential = request.POST.get("password") if action == ACTION else request.POST.get("invite_code")
        if not username or not credential:
            return None
        account = _digest("account", username.casefold())
        client = _digest("client", _client(request))
        try:
            if _reserve(account, client, action):
                return None
        except DatabaseError:
            return _unavailable(request, action)
        is_login = action == ACTION
        template = "registration/login.html" if is_login else "registration/signup.html"
        context = {"sign_in_limited": True} if is_login else {"signup_limited": True}
        response = render(request, template, context, status=429)
        response["Retry-After"] = str(settings.LOGIN_WINDOW_SECONDS)
        add_never_cache_headers(response)
        return response
