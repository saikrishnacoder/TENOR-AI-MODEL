"""Owner approvals for sensitive actions.

An approval is bound to the owner, the action, the tool (when applicable) and
the SHA-256 digest of the canonical arguments. Approvals expire, are single-use
and can only be decided by their owner; they are never shared between owners.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from mie.core.exceptions import ToolNotFoundError, ToolPermissionDeniedError
from mie.tools.schemas import (
    ApprovalAction,
    ApprovalList,
    ApprovalRecord,
    ApprovalStatus,
    arguments_preview,
    digest_arguments,
    validate_owner_id,
)
from mie.tools.store import SQLiteToolStore


class ApprovalManager:
    def __init__(self, store: SQLiteToolStore, ttl_seconds: float) -> None:
        self.store = store
        self.ttl_seconds = ttl_seconds

    def request(
        self,
        owner_id: str,
        action: ApprovalAction,
        *,
        tool: str | None,
        arguments: dict[str, Any],
        now: datetime | None = None,
    ) -> ApprovalRecord:
        owner = validate_owner_id(owner_id)
        moment = now or datetime.now(UTC)
        self.store.expire_stale_approvals(moment)
        digest = digest_arguments(arguments)
        existing = self.store.find_reusable_approval(
            owner_id=owner,
            action=action,
            tool=tool,
            arguments_digest=digest,
            now=moment,
        )
        if existing is not None:
            return existing
        return self.store.create_approval(
            owner_id=owner,
            action=action,
            tool=tool,
            arguments_digest=digest,
            arguments_preview=arguments_preview(arguments),
            created_at=moment,
            expires_at=moment + timedelta(seconds=self.ttl_seconds),
        )

    def get(self, owner_id: str, approval_id: str) -> ApprovalRecord | None:
        owner = validate_owner_id(owner_id)
        return self.store.get_approval(owner, approval_id)

    def decide(self, owner_id: str, approval_id: str, *, approve: bool) -> ApprovalRecord:
        owner = validate_owner_id(owner_id)
        now = datetime.now(UTC)
        self.store.expire_stale_approvals(now)
        record = self.store.get_approval(owner, approval_id)
        if record is None:
            raise ToolNotFoundError("Approval request not found", approval_id=approval_id)
        if record.status == ApprovalStatus.EXPIRED or record.expires_at <= now:
            raise ToolPermissionDeniedError(
                "Approval request has expired", approval_id=approval_id, expired=True
            )
        if record.status != ApprovalStatus.PENDING:
            raise ToolPermissionDeniedError(
                f"Approval request is already {record.status.value}",
                approval_id=approval_id,
                status=record.status.value,
            )
        updated = self.store.decide_approval(
            owner_id=owner, approval_id=approval_id, approve=approve, now=now
        )
        if updated is None:
            raise ToolPermissionDeniedError(
                "Approval request is no longer pending", approval_id=approval_id
            )
        return updated

    def consume(
        self,
        owner_id: str,
        approval_id: str,
        action: ApprovalAction,
        tool: str | None,
        arguments: dict[str, Any],
    ) -> bool:
        owner = validate_owner_id(owner_id)
        return self.store.consume_approval(
            owner_id=owner,
            approval_id=approval_id,
            action=action,
            tool=tool,
            arguments_digest=digest_arguments(arguments),
            now=datetime.now(UTC),
        )

    def list(
        self,
        owner_id: str,
        *,
        status: ApprovalStatus | None = None,
        limit: int = 50,
    ) -> ApprovalList:
        owner = validate_owner_id(owner_id)
        self.store.expire_stale_approvals(datetime.now(UTC))
        records = self.store.list_approvals(owner, status=status, limit=limit)
        return ApprovalList(count=len(records), approvals=records)
