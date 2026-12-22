"""The single execution path for every tool call.

Order of operations: resolve tool → validate owner and arguments (size, then
schema) → permission policy → owner approval (when required) → bounded
execution in a worker thread with a timeout → output schema and size
validation → audit record. Every attempt, successful or not, writes exactly
one audit row.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from mie.config.settings import Settings
from mie.core.exceptions import (
    MieError,
    ToolApprovalRequiredError,
    ToolError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolOutputValidationError,
    ToolPermissionDeniedError,
    ToolTimeoutError,
    ToolValidationError,
)
from mie.tools.approvals import ApprovalManager
from mie.tools.policy import PermissionManager
from mie.tools.registry import Tool, ToolContext, ToolLimits, ToolRegistry
from mie.tools.schemas import (
    ApprovalAction,
    ApprovalRecord,
    ApprovalStatus,
    ToolResult,
    ToolStatus,
    arguments_preview,
    canonical_arguments,
    digest_arguments,
    validate_owner_id,
)
from mie.tools.store import SQLiteToolStore

logger = logging.getLogger("mie.tools.audit")

_ERROR_MESSAGE_LIMIT = 300


def sanitise_text(text: str) -> str:
    """Strip C0/C1 control characters except tab, newline and carriage return."""
    return "".join(
        ch
        if ch in "\t\n\r" or (ord(ch) >= 32 and ord(ch) != 127 and not 128 <= ord(ch) <= 159)
        else " "
        for ch in text
    )


def _sanitise_value(value: Any) -> Any:
    if isinstance(value, str):
        return sanitise_text(value)
    if isinstance(value, list):
        return [_sanitise_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _sanitise_value(item) for key, item in value.items()}
    return value


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        policy: PermissionManager,
        approvals: ApprovalManager,
        store: SQLiteToolStore,
        settings: Settings,
    ) -> None:
        self.registry = registry
        self.policy = policy
        self.approvals = approvals
        self.store = store
        self.settings = settings

    # ------------------------------------------------------------------ public
    def execute(
        self,
        owner_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session_id: str | None = None,
        approval_id: str | None = None,
        knowledge: Any = None,
    ) -> ToolResult:
        call_id = uuid.uuid4().hex
        started = time.perf_counter()
        try:
            owner = validate_owner_id(owner_id)
        except ValueError as exc:
            raise ToolValidationError(str(exc), call_id=call_id) from exc
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ToolValidationError("tool name must be a non-empty string", call_id=call_id)
        if not isinstance(arguments, dict):
            raise ToolValidationError("arguments must be a JSON object", call_id=call_id)
        try:
            canonical = canonical_arguments(arguments)
        except (TypeError, ValueError) as exc:
            audit_id = self._write_audit(
                owner,
                tool_name,
                call_id,
                ToolStatus.VALIDATION_ERROR,
                call_id,
                "",
                "tool_validation_error",
                "arguments are not JSON-serialisable",
                started,
                0,
                None,
            )
            raise ToolValidationError(
                "Tool arguments must be JSON-serialisable",
                call_id=call_id,
                audit_id=audit_id,
            ) from exc
        digest = digest_arguments(arguments)
        preview = arguments_preview(arguments)
        audit_ref: dict[str, str | None] = {"approval_id": None}

        def fail(
            exc: MieError,
            status: ToolStatus,
            output_bytes: int = 0,
        ) -> MieError:
            audit_id = self._write_audit(
                owner,
                tool_name,
                call_id,
                status,
                digest,
                preview,
                exc.code,
                exc.message,
                started,
                output_bytes,
                audit_ref["approval_id"],
            )
            exc.details.setdefault("call_id", call_id)
            exc.details.setdefault("audit_id", audit_id)
            return exc

        tool = self.registry.get(tool_name)
        if tool is None:
            raise fail(
                ToolNotFoundError(f"Unknown tool: {tool_name}", tool=tool_name),
                ToolStatus.NOT_FOUND,
            )
        if len(canonical.encode("utf-8")) > self.settings.tool_max_input_bytes:
            raise fail(
                ToolValidationError(
                    "Tool arguments exceed the maximum input size",
                    max_bytes=self.settings.tool_max_input_bytes,
                ),
                ToolStatus.VALIDATION_ERROR,
            )
        try:
            validated = tool.input_model.model_validate(arguments)
        except ValidationError as exc:
            errors = [
                {
                    "loc": ".".join(str(part) for part in error["loc"]),
                    "msg": error["msg"],
                    "type": error["type"],
                }
                for error in exc.errors()[:10]
            ]
            raise fail(
                ToolValidationError("Invalid tool arguments", errors=errors, tool=tool_name),
                ToolStatus.VALIDATION_ERROR,
            ) from exc

        try:
            decision = self.policy.check(owner, tool_name)
        except ToolPermissionDeniedError as exc:
            raise fail(exc, ToolStatus.DENIED) from exc

        used_approval: str | None = None
        if decision.requires_approval:
            used_approval = self._resolve_approval(
                owner, tool_name, arguments, approval_id, audit_ref, fail
            )

        limits = ToolLimits(
            timeout_seconds=self._effective_timeout(tool),
            max_input_bytes=self.settings.tool_max_input_bytes,
            max_output_bytes=self.settings.tool_max_output_bytes,
            max_document_bytes=self.settings.tool_max_document_bytes,
            max_document_chars=self.settings.tool_max_document_chars,
        )
        ctx = ToolContext(
            owner_id=owner,
            session_id=session_id,
            limits=limits,
            allowed_dirs=self.policy.allowed_directories(owner),
            knowledge=knowledge,
        )

        holder: dict[str, Any] = {}

        def _run() -> None:
            try:
                holder["value"] = tool.handler(validated, ctx)
            except Exception as exc:  # forwarded to the caller thread for auditing
                holder["error"] = exc

        thread = threading.Thread(target=_run, name=f"mie-tool-{tool_name}", daemon=True)
        thread.start()
        thread.join(limits.timeout_seconds)
        if thread.is_alive():
            ctx.cancel_event.set()
            raise fail(
                ToolTimeoutError(
                    f"Tool '{tool_name}' exceeded its {limits.timeout_seconds:g}s timeout",
                    tool=tool_name,
                    timeout_seconds=limits.timeout_seconds,
                ),
                ToolStatus.TIMEOUT,
            )

        error = holder.get("error")
        if error is not None:
            if isinstance(error, ToolError):
                if isinstance(error, ToolTimeoutError):
                    status = ToolStatus.TIMEOUT
                elif isinstance(error, ToolValidationError):
                    status = ToolStatus.VALIDATION_ERROR
                elif isinstance(error, ToolApprovalRequiredError):
                    status = ToolStatus.APPROVAL_REQUIRED
                elif isinstance(error, ToolPermissionDeniedError):
                    status = ToolStatus.DENIED
                else:
                    status = ToolStatus.ERROR
                raise fail(error, status) from error
            if isinstance(error, MieError):
                wrapped = ToolExecutionError(str(error), tool=tool_name, error_code=error.code)
                raise fail(wrapped, ToolStatus.ERROR) from error
            logger.warning(
                "tool.execution_failed tool=%s error_type=%s", tool_name, type(error).__name__
            )
            raise fail(
                ToolExecutionError(
                    f"Tool '{tool_name}' failed unexpectedly",
                    tool=tool_name,
                    error_type=type(error).__name__,
                ),
                ToolStatus.ERROR,
            ) from error

        raw_result = holder.get("value")
        if not isinstance(raw_result, tool.output_model):
            raise fail(
                ToolOutputValidationError(
                    f"Tool '{tool_name}' returned output that does not match its schema",
                    tool=tool_name,
                ),
                ToolStatus.ERROR,
            )
        output = _sanitise_value(raw_result.model_dump(mode="json"))
        output_bytes = len(json.dumps(output, ensure_ascii=False, default=str).encode("utf-8"))
        if output_bytes > self.settings.tool_max_output_bytes:
            raise fail(
                ToolOutputValidationError(
                    "Tool output exceeds the maximum output size",
                    tool=tool_name,
                    max_bytes=self.settings.tool_max_output_bytes,
                    output_bytes=output_bytes,
                ),
                ToolStatus.ERROR,
                output_bytes=output_bytes,
            )

        duration_ms = (time.perf_counter() - started) * 1000.0
        audit_id = self._write_audit(
            owner,
            tool_name,
            call_id,
            ToolStatus.SUCCESS,
            digest,
            preview,
            None,
            None,
            started,
            output_bytes,
            used_approval,
        )
        logger.info(
            "tool.call owner=%s tool=%s call_id=%s status=success duration_ms=%.2f audit_id=%s",
            owner,
            tool_name,
            call_id,
            duration_ms,
            audit_id,
        )
        return ToolResult(
            call_id=call_id,
            tool=tool_name,
            owner_id=owner,
            status=ToolStatus.SUCCESS,
            output=output,
            untrusted=True,
            duration_ms=duration_ms,
            audit_id=audit_id,
            approval_id=used_approval,
            executed_at=datetime.now(UTC),
        )

    # ------------------------------------------------------------------ internals
    def _effective_timeout(self, tool: Tool) -> float:
        ceiling = self.settings.tool_timeout_seconds
        if tool.timeout_seconds is None:
            return ceiling
        return min(float(tool.timeout_seconds), ceiling)

    def _resolve_approval(
        self,
        owner: str,
        tool_name: str,
        arguments: dict[str, Any],
        approval_id: str | None,
        audit_ref: dict[str, str | None],
        fail: Any,
    ) -> str:
        digest = digest_arguments(arguments)

        def request_fresh(reason: str, message: str, existing_id: str | None = None) -> None:
            pending: ApprovalRecord = self.approvals.request(
                owner, ApprovalAction.TOOL_CALL, tool=tool_name, arguments=arguments
            )
            raise fail(
                ToolApprovalRequiredError(
                    message,
                    tool=tool_name,
                    approval_id=pending.approval_id,
                    reason=reason,
                    expires_at=pending.expires_at.isoformat(),
                    requested_approval_id=existing_id,
                ),
                ToolStatus.APPROVAL_REQUIRED,
            )

        if not approval_id:
            request_fresh("approval_required", f"Tool '{tool_name}' requires owner approval")
        record = self.approvals.get(owner, str(approval_id))
        if record is None:
            request_fresh(
                "approval_not_found",
                "Approval request was not found for this owner; a new approval is required",
                str(approval_id),
            )
        assert record is not None
        if (
            record.action != ApprovalAction.TOOL_CALL
            or record.tool != tool_name
            or record.arguments_digest != digest
        ):
            request_fresh(
                "approval_mismatch",
                "Approval does not match this tool call; approval is bound to the exact arguments",
                str(approval_id),
            )
        # Only an approval owned by this caller may appear in this caller's audit row.
        audit_ref["approval_id"] = record.approval_id
        if record.status == ApprovalStatus.DENIED:
            raise fail(
                ToolPermissionDeniedError(
                    "Owner denied approval for this tool call",
                    tool=tool_name,
                    approval_id=record.approval_id,
                    reason="approval_denied",
                ),
                ToolStatus.DENIED,
            )
        now = datetime.now(UTC)
        if record.status == ApprovalStatus.EXPIRED or record.expires_at <= now:
            request_fresh(
                "approval_expired",
                "Approval has expired; a new approval is required",
                record.approval_id,
            )
        if record.status == ApprovalStatus.PENDING:
            raise fail(
                ToolApprovalRequiredError(
                    "Approval is still pending owner decision",
                    tool=tool_name,
                    approval_id=record.approval_id,
                    reason="approval_pending",
                    expires_at=record.expires_at.isoformat(),
                ),
                ToolStatus.APPROVAL_REQUIRED,
            )
        if record.status != ApprovalStatus.APPROVED:
            request_fresh(
                "approval_already_used",
                "Approval was already used; a new approval is required",
                record.approval_id,
            )
        if not self.approvals.consume(
            owner, record.approval_id, ApprovalAction.TOOL_CALL, tool_name, arguments
        ):
            request_fresh(
                "approval_not_consumable",
                "Approval could not be consumed; a new approval is required",
                record.approval_id,
            )
        return record.approval_id

    def _write_audit(
        self,
        owner: str,
        tool: str,
        call_id: str,
        status: ToolStatus,
        digest: str,
        preview: str,
        error_code: str | None,
        error_message: str | None,
        started: float,
        output_bytes: int,
        approval_id: str | None,
    ) -> int:
        duration_ms = (time.perf_counter() - started) * 1000.0
        safe_message = None
        if error_message is not None:
            safe_message = sanitise_text(error_message)[:_ERROR_MESSAGE_LIMIT]
        audit_id = self.store.insert_audit(
            timestamp=datetime.now(UTC),
            owner_id=owner,
            tool=tool,
            call_id=call_id,
            status=status,
            arguments_digest=digest,
            arguments_preview=preview,
            error_code=error_code,
            error_message=safe_message,
            duration_ms=duration_ms,
            output_bytes=output_bytes,
            approval_id=approval_id,
        )
        logger.info(
            "tool.call owner=%s tool=%s call_id=%s status=%s error_code=%s "
            "duration_ms=%.2f audit_id=%s",
            owner,
            tool,
            call_id,
            status.value,
            error_code,
            duration_ms,
            audit_id,
        )
        return audit_id
