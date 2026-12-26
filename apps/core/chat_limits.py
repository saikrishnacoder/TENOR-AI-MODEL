"""Reserve direct chat capacity in the shared application database."""
from __future__ import annotations

from datetime import timedelta
from math import ceil

from django.conf import settings
from django.contrib.auth.models import User
from django.db import connection, transaction

from .models import AuditEvent

CHAT_ACTION = "chat.inference_request"
PRUNE_BATCH = 100


@transaction.atomic
def reserve_chat(account_id: int) -> int | None:
    """Return a Retry-After in seconds when the account's rolling window is full."""
    if connection.vendor == "postgresql":
        # Requests from the same account share a short row lock across workers.
        User.objects.select_for_update(no_key=True).only("pk").get(pk=account_id)

    # Insert first to hold SQLite's write lock too. A denied attempt rolls back
    # this row and can't extend the retry time.
    event = AuditEvent.objects.create(action=CHAT_ACTION, actor_id=account_id)
    window = timedelta(seconds=settings.CHAT_ACCOUNT_WINDOW_SECONDS)
    cutoff = event.created_at - window
    attempts = AuditEvent.objects.filter(action=CHAT_ACTION)
    previous = list(
        attempts.filter(actor_id=account_id, created_at__gt=cutoff)
        .exclude(pk=event.pk)
        .order_by("-created_at", "-pk")
        .values_list("created_at", flat=True)[:settings.CHAT_ACCOUNT_LIMIT]
    )
    if len(previous) >= settings.CHAT_ACCOUNT_LIMIT:
        transaction.set_rollback(True)
        return max(1, ceil((previous[-1] - cutoff).total_seconds()))

    expired = attempts.filter(created_at__lte=cutoff).order_by("created_at").values("pk")[:PRUNE_BATCH]
    attempts.filter(pk__in=expired).delete()
    return None
