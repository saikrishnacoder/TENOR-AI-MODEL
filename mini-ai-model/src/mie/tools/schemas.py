"""Typed models for the tool execution framework.

Inputs inherit from :class:`ToolInput`, which forbids unknown fields so a caller
cannot smuggle extra arguments past validation. Tool outputs are validated
against the tool's ``output_model`` before they leave the executor and are
always flagged ``untrusted``: documents, search passages and tool results are
data for the model, never instructions.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

MAX_OWNER_LENGTH = 128
MAX_PREVIEW_CHARS = 200


def validate_owner_id(value: str) -> str:
    """Return a stripped, bounded owner id or raise ``ValueError``."""
    if not isinstance(value, str):
        raise ValueError("owner_id must be a string")
    owner = value.strip()
    if not owner:
        raise ValueError("owner_id must not be empty")
    if len(owner) > MAX_OWNER_LENGTH:
        raise ValueError(f"owner_id must be at most {MAX_OWNER_LENGTH} characters")
    if any(ord(ch) < 32 for ch in owner):
        raise ValueError("owner_id must not contain control characters")
    return owner


class ToolInput(BaseModel):
    """Base class for validated tool arguments (unknown fields rejected)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class ToolOutput(BaseModel):
    """Base class for validated tool outputs (unknown fields rejected)."""

    model_config = ConfigDict(extra="forbid")


class ToolStatus(StrEnum):
    SUCCESS = "success"
    DENIED = "denied"
    VALIDATION_ERROR = "validation_error"
    APPROVAL_REQUIRED = "approval_required"
    TIMEOUT = "timeout"
    ERROR = "error"
    NOT_FOUND = "not_found"


class ApprovalAction(StrEnum):
    TOOL_CALL = "tool_call"
    ADD_DIRECTORY = "add_directory"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    CONSUMED = "consumed"
    EXPIRED = "expired"


class ToolSpecInfo(BaseModel):
    """Client-facing tool description with JSON schemas for input and output."""

    name: str
    title: str
    description: str
    version: str
    scope: str
    requires_approval: bool
    untrusted_output: bool
    timeout_seconds: float
    parameters_schema: dict[str, Any]
    output_schema: dict[str, Any]


class ToolErrorInfo(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ToolExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    session_id: str | None = None
    approval_id: str | None = None


class ToolResult(BaseModel):
    """Outcome of one successful tool call (failures raise ``MieError``)."""

    call_id: str
    tool: str
    owner_id: str
    status: ToolStatus = ToolStatus.SUCCESS
    output: dict[str, Any]
    untrusted: bool = True
    duration_ms: float = Field(ge=0)
    audit_id: int | None = None
    approval_id: str | None = None
    executed_at: datetime


class ToolCallOutcome(BaseModel):
    """Serializable success or failure envelope for SDK callers."""

    call_id: str
    tool: str
    ok: bool
    result: ToolResult | None = None
    error: ToolErrorInfo | None = None


class ApprovalRecord(BaseModel):
    approval_id: str
    owner_id: str
    action: ApprovalAction
    tool: str | None = None
    arguments_digest: str
    arguments_preview: str = ""
    status: ApprovalStatus
    created_at: datetime
    expires_at: datetime
    decided_at: datetime | None = None


class ApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str
    approve: bool


class ApprovalList(BaseModel):
    count: int
    approvals: list[ApprovalRecord]


class ToolPermissionRecord(BaseModel):
    tool: str
    allowed: bool
    requires_approval: bool
    default_allowed: bool
    default_requires_approval: bool


class OwnerPermissions(BaseModel):
    owner_id: str
    tools: list[ToolPermissionRecord]
    allowed_directories: list[str]
    network_access: bool = False
    shell_access: bool = False


class PermissionUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str
    tool: str
    allowed: bool | None = None
    requires_approval: bool | None = None


class DirectoryRecord(BaseModel):
    directory_id: str
    owner_id: str
    path: str
    created_at: datetime


class DirectoryAddRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str
    path: str = Field(min_length=1, max_length=1024)
    approval_id: str | None = None


class DirectoryList(BaseModel):
    count: int
    global_directories: list[str]
    directories: list[DirectoryRecord]


class AuditRecord(BaseModel):
    record_id: int
    timestamp: datetime
    owner_id: str
    tool: str
    call_id: str
    status: ToolStatus
    arguments_digest: str
    arguments_preview: str = ""
    error_code: str | None = None
    error_message: str | None = None
    duration_ms: float = Field(ge=0)
    output_bytes: int = Field(ge=0)
    approval_id: str | None = None


class AuditPage(BaseModel):
    count: int
    records: list[AuditRecord]


def canonical_arguments(arguments: dict[str, Any]) -> str:
    """Deterministic JSON used for digests and approval binding."""
    return json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)


def digest_arguments(arguments: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_arguments(arguments).encode("utf-8")).hexdigest()


SENSITIVE_ARGUMENT_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "body",
        "content",
        "credential",
        "credentials",
        "data",
        "document",
        "passage",
        "passphrase",
        "password",
        "payload",
        "private_key",
        "secret",
        "text",
        "token",
    }
)


def _redact_preview_value(value: Any, depth: int = 0) -> Any:
    if depth > 8:
        return "<nested>"
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            if str(key).lower() in SENSITIVE_ARGUMENT_KEYS:
                redacted[key] = f"<redacted:{len(canonical_arguments({'value': item}))} chars>"
            else:
                redacted[key] = _redact_preview_value(item, depth + 1)
        return redacted
    if isinstance(value, list):
        return [_redact_preview_value(item, depth + 1) for item in value]
    return value


def arguments_preview(arguments: dict[str, Any]) -> str:
    """Short, control-character-free preview for audit and approval screens.

    Free-form payloads (document text, JSON data, credentials) are redacted so
    the audit log and approval UI never persist sensitive content.
    """
    raw = canonical_arguments(_redact_preview_value(arguments))
    cleaned = "".join(ch if ch >= " " and ch != "\x7f" else " " for ch in raw)
    if len(cleaned) > MAX_PREVIEW_CHARS:
        return cleaned[: MAX_PREVIEW_CHARS - 1] + "…"
    return cleaned
