"""ToolManager: one façade over registry, permissions, approvals, audit and executor."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from mie.config.settings import Settings
from mie.core.exceptions import (
    ToolApprovalRequiredError,
    ToolNotFoundError,
    ToolPermissionDeniedError,
    ToolValidationError,
)
from mie.tools.approvals import ApprovalManager
from mie.tools.builtins import build_default_registry
from mie.tools.executor import ToolExecutor
from mie.tools.policy import PermissionManager, normalise_directory
from mie.tools.registry import ToolRegistry
from mie.tools.schemas import (
    ApprovalAction,
    ApprovalList,
    ApprovalRecord,
    ApprovalStatus,
    AuditPage,
    AuditRecord,
    DirectoryList,
    DirectoryRecord,
    OwnerPermissions,
    ToolExecuteRequest,
    ToolResult,
    ToolSpecInfo,
    ToolStatus,
    digest_arguments,
    validate_owner_id,
)
from mie.tools.store import SQLiteToolStore

_DIRECTORY_AUDIT_TOOL = "directory_management"
_DIRECTORY_AUDIT_PREVIEW = '{"action":"add_directory"}'


class ToolManager:
    def __init__(
        self,
        settings: Settings,
        knowledge: Any = None,
        *,
        registry: ToolRegistry | None = None,
        store: SQLiteToolStore | None = None,
    ) -> None:
        self.settings = settings
        self.knowledge = knowledge
        self.registry = registry or build_default_registry()
        self.store = store or SQLiteToolStore(settings.tool_database_path)
        global_dirs = [settings.tool_files_directory, *settings.tool_allowed_dirs]
        self.policy = PermissionManager(self.store, self.registry, global_dirs)
        self.approvals = ApprovalManager(self.store, settings.tool_approval_ttl_seconds)
        self.executor = ToolExecutor(
            self.registry, self.policy, self.approvals, self.store, settings
        )

    # ------------------------------------------------------------------ tools
    def list_tools(self) -> list[ToolSpecInfo]:
        return self.registry.describe(self.settings.tool_timeout_seconds)

    def get_tool(self, name: str) -> ToolSpecInfo:
        return self.registry.require(name).describe(self.settings.tool_timeout_seconds)

    def execute(
        self,
        owner_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session_id: str | None = None,
        approval_id: str | None = None,
    ) -> ToolResult:
        return self.executor.execute(
            owner_id,
            tool_name,
            arguments,
            session_id=session_id,
            approval_id=approval_id,
            knowledge=self.knowledge,
        )

    def execute_request(self, request: ToolExecuteRequest, tool_name: str) -> ToolResult:
        return self.execute(
            request.owner_id,
            tool_name,
            request.arguments,
            session_id=request.session_id,
            approval_id=request.approval_id,
        )

    # ------------------------------------------------------------------ permissions
    def owner_permissions(self, owner_id: str) -> OwnerPermissions:
        return self.policy.owner_permissions(owner_id)

    def update_permission(
        self,
        owner_id: str,
        tool_name: str,
        *,
        allowed: bool | None = None,
        requires_approval: bool | None = None,
    ) -> OwnerPermissions:
        try:
            self.policy.update_permission(
                owner_id, tool_name, allowed=allowed, requires_approval=requires_approval
            )
        except ValueError as exc:
            raise ToolValidationError(str(exc)) from exc
        return self.policy.owner_permissions(owner_id)

    # ------------------------------------------------------------------ directories
    def list_directories(self, owner_id: str) -> DirectoryList:
        try:
            return self.policy.list_directories(owner_id)
        except ValueError as exc:
            raise ToolValidationError(str(exc)) from exc

    def add_directory(
        self, owner_id: str, path: str, *, approval_id: str | None = None
    ) -> DirectoryRecord:
        """Approve and add an owner directory; always gated by owner approval."""
        try:
            owner = validate_owner_id(owner_id)
        except ValueError as exc:
            raise ToolValidationError(str(exc)) from exc
        resolved = normalise_directory(path)
        if self.store.directory_exists(owner, str(resolved)):
            raise ToolValidationError("Directory is already approved for this owner")
        arguments = {"path": str(resolved)}
        digest = digest_arguments(arguments)
        started = datetime.now(UTC)
        try:
            consumed = self._authorise_action(
                owner, approval_id, ApprovalAction.ADD_DIRECTORY, None, arguments, digest
            )
        except (ToolApprovalRequiredError, ToolPermissionDeniedError) as exc:
            self.store.insert_audit(
                timestamp=started,
                owner_id=owner,
                tool=_DIRECTORY_AUDIT_TOOL,
                call_id=exc.details.get("approval_id") or approval_id or "none",
                status=(
                    ToolStatus.APPROVAL_REQUIRED
                    if isinstance(exc, ToolApprovalRequiredError)
                    else ToolStatus.DENIED
                ),
                arguments_digest=digest,
                arguments_preview=_DIRECTORY_AUDIT_PREVIEW,
                error_code=exc.code,
                error_message=exc.message,
                duration_ms=0.0,
                output_bytes=0,
                approval_id=exc.details.get("approval_id"),
            )
            raise
        record = self.policy.add_directory(owner, resolved)
        self.store.insert_audit(
            timestamp=datetime.now(UTC),
            owner_id=owner,
            tool=_DIRECTORY_AUDIT_TOOL,
            call_id=consumed,
            status=ToolStatus.SUCCESS,
            arguments_digest=digest,
            arguments_preview=_DIRECTORY_AUDIT_PREVIEW,
            error_code=None,
            error_message=None,
            duration_ms=0.0,
            output_bytes=0,
            approval_id=consumed,
        )
        return record

    def remove_directory(self, owner_id: str, directory_id: str) -> bool:
        try:
            removed = self.policy.remove_directory(owner_id, directory_id)
        except ValueError as exc:
            raise ToolValidationError(str(exc)) from exc
        if not removed:
            raise ToolNotFoundError("Approved directory not found", directory_id=directory_id)
        return True

    def _authorise_action(
        self,
        owner: str,
        approval_id: str | None,
        action: ApprovalAction,
        tool: str | None,
        arguments: dict[str, Any],
        digest: str,
    ) -> str:
        def require_fresh(message: str, reason: str) -> None:
            pending = self.approvals.request(owner, action, tool=tool, arguments=arguments)
            raise ToolApprovalRequiredError(
                message,
                approval_id=pending.approval_id,
                reason=reason,
                expires_at=pending.expires_at.isoformat(),
            )

        if not approval_id:
            require_fresh("This action requires explicit owner approval", "approval_required")
        record = self.approvals.get(owner, str(approval_id))
        if record is None or record.action != action or record.tool != tool:
            require_fresh(
                "Approval request was not found or does not match this action",
                "approval_mismatch",
            )
        assert record is not None
        if record.arguments_digest != digest:
            require_fresh(
                "Approval is bound to different arguments; a new approval is required",
                "approval_mismatch",
            )
        if record.status == ApprovalStatus.DENIED:
            raise ToolPermissionDeniedError(
                "Owner denied approval for this action",
                approval_id=record.approval_id,
                reason="approval_denied",
            )
        now = datetime.now(UTC)
        if record.status == ApprovalStatus.EXPIRED or record.expires_at <= now:
            require_fresh("Approval has expired; a new approval is required", "approval_expired")
        if record.status == ApprovalStatus.PENDING:
            raise ToolApprovalRequiredError(
                "Approval is still pending owner decision",
                approval_id=record.approval_id,
                reason="approval_pending",
                expires_at=record.expires_at.isoformat(),
            )
        if record.status != ApprovalStatus.APPROVED:
            require_fresh(
                "Approval was already used; a new approval is required", "approval_already_used"
            )
        if not self.approvals.consume(owner, record.approval_id, action, tool, arguments):
            require_fresh(
                "Approval could not be consumed; a new approval is required",
                "approval_not_consumable",
            )
        return record.approval_id

    # ------------------------------------------------------------------ approvals
    def list_approvals(
        self,
        owner_id: str,
        *,
        status: ApprovalStatus | None = None,
        limit: int = 50,
    ) -> ApprovalList:
        try:
            return self.approvals.list(owner_id, status=status, limit=limit)
        except ValueError as exc:
            raise ToolValidationError(str(exc)) from exc

    def decide_approval(self, owner_id: str, approval_id: str, *, approve: bool) -> ApprovalRecord:
        try:
            return self.approvals.decide(owner_id, approval_id, approve=approve)
        except ValueError as exc:
            raise ToolValidationError(str(exc)) from exc

    # ------------------------------------------------------------------ audit
    def list_audit(
        self,
        owner_id: str,
        *,
        tool: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> AuditPage:
        try:
            owner = validate_owner_id(owner_id)
        except ValueError as exc:
            raise ToolValidationError(str(exc)) from exc
        records = self.store.list_audit(owner, tool=tool, limit=limit, offset=offset)
        return AuditPage(count=len(records), records=records)

    def get_audit(self, owner_id: str, record_id: int) -> AuditRecord:
        try:
            owner = validate_owner_id(owner_id)
        except ValueError as exc:
            raise ToolValidationError(str(exc)) from exc
        record = self.store.get_audit(owner, record_id)
        if record is None:
            raise ToolNotFoundError("Audit record not found", record_id=record_id)
        return record

    def close(self) -> None:
        self.store.close()
