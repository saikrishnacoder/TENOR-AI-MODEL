"""Engine tests for the MIE tool framework: registry, builtins, limits, approvals, audit."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field

from mie.core.exceptions import (
    ToolApprovalRequiredError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolOutputValidationError,
    ToolPermissionDeniedError,
    ToolTimeoutError,
    ToolValidationError,
)
from mie.tools import (
    ApprovalAction,
    ApprovalStatus,
    ToolManager,
    ToolStatus,
    build_default_registry,
)
from mie.tools.registry import ToolContext, make_tool
from mie.tools.schemas import ToolInput, ToolOutput
from tests.conftest import make_settings
from tests.knowledge_fixtures import make_manager as make_knowledge_manager

OWNER = "alice"
OTHER = "bob"


def build_manager(tmp_path: Path, **overrides: Any) -> tuple[Any, ToolManager]:
    settings = make_settings(tmp_path, **overrides)
    settings.ensure_directories()
    return settings, ToolManager(settings)


def test_default_registry_exposes_six_tools_with_schemas(tmp_path: Path) -> None:
    _settings, manager = build_manager(tmp_path)
    tools = manager.list_tools()
    names = [tool.name for tool in tools]
    assert names == [
        "calculator",
        "datetime",
        "document_reader",
        "file_metadata",
        "json_processor",
        "knowledge_search",
    ]
    for tool in tools:
        assert tool.parameters_schema["type"] == "object"
        assert tool.parameters_schema["additionalProperties"] is False
        assert tool.output_schema["type"] == "object"
        assert tool.untrusted_output is True
        assert tool.timeout_seconds > 0
    reader = manager.get_tool("document_reader")
    assert reader.requires_approval is True
    permissions = manager.owner_permissions(OWNER)
    assert permissions.network_access is False
    assert permissions.shell_access is False
    assert not any(
        marker in name
        for name in names
        for marker in ("shell", "exec", "http", "fetch", "network", "browser")
    )


def test_registry_rejects_duplicate_and_unknown_tools(tmp_path: Path) -> None:
    registry = build_default_registry()
    with pytest.raises(ValueError, match="already registered"):
        registry.register(registry.require("calculator"))
    _settings, manager = build_manager(tmp_path)
    with pytest.raises(ToolNotFoundError) as excinfo:
        manager.execute(OWNER, "shell_exec", {"command": "whoami"})
    assert excinfo.value.details["audit_id"] > 0
    records = manager.list_audit(OWNER).records
    assert records[0].status == ToolStatus.NOT_FOUND
    assert records[0].tool == "shell_exec"


def test_calculator_valid_expressions(tmp_path: Path) -> None:
    _settings, manager = build_manager(tmp_path)
    cases = {
        "(2 + 3) * 4 - 10 / 2 ** 2": 17.5,
        "sqrt(16) + max(1, 2, 3)": 7.0,
        "round(pi, 2)": 3.14,
        "-3 + abs(-4)": 1.0,
    }
    for expression, expected in cases.items():
        result = manager.execute(OWNER, "calculator", {"expression": expression})
        assert result.output["result"] == pytest.approx(expected)
        assert result.untrusted is True
        assert result.audit_id is not None
        assert result.status == ToolStatus.SUCCESS


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hacked')",
        "().__class__.__bases__[0].__subclasses__()",
        "eval('1+1')",
        "open('secret.txt')",
        "'a' * 3",
        "9 ** 9 ** 9",
        "2 ** 1000",
        "True + 1",
        "[x for x in range(3)]",
        "lambda: 1",
        "1 if 1 else 2",
        "x + 1",
        "round(1, n=2)",
        "round(1, 99)",
        "1 +",
        " ",
    ],
)
def test_calculator_rejects_code_like_or_exhausting_input(tmp_path: Path, expression: str) -> None:
    _settings, manager = build_manager(tmp_path)
    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "calculator", {"expression": expression})


def test_calculator_reports_math_errors_and_length_limits(tmp_path: Path) -> None:
    _settings, manager = build_manager(tmp_path)
    with pytest.raises(ToolExecutionError, match="Division by zero"):
        manager.execute(OWNER, "calculator", {"expression": "1 / 0"})
    with pytest.raises(ToolExecutionError):
        manager.execute(OWNER, "calculator", {"expression": "sqrt(-1)"})
    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "calculator", {"expression": "1+" * 300 + "1"})
    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "calculator", {"expression": "+".join(["1"] * 40)})


def test_datetime_operations_and_validation(tmp_path: Path) -> None:
    _settings, manager = build_manager(tmp_path)
    now = manager.execute(OWNER, "datetime", {"operation": "now", "timezone": "UTC"})
    assert now.output["value"].endswith("+00:00")
    assert isinstance(now.output["epoch_seconds"], float)

    added = manager.execute(
        OWNER,
        "datetime",
        {
            "operation": "add",
            "timezone": "UTC",
            "base": "2026-01-01T00:00:00+00:00",
            "days": 2,
            "hours": 3,
        },
    )
    assert added.output["value"] == "2026-01-03T03:00:00+00:00"

    diff = manager.execute(
        OWNER,
        "datetime",
        {
            "operation": "diff",
            "start": "2026-01-01T00:00:00+00:00",
            "end": "2026-01-02T12:00:00+00:00",
            "unit": "days",
        },
    )
    assert diff.output["difference"] == pytest.approx(1.5)

    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "datetime", {"operation": "now", "timezone": "../../etc/passwd"})
    with pytest.raises(ToolValidationError):
        manager.execute(
            OWNER,
            "datetime",
            {"operation": "add", "base": "2026-01-01T00:00:00"},
        )
    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "datetime", {"operation": "diff", "start": "2026-01-01"})
    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "datetime", {"operation": "now", "timezone": "Mars/Olympus"})


def test_json_processor_operations_and_hostile_input(tmp_path: Path) -> None:
    _settings, manager = build_manager(tmp_path, tool_max_input_bytes=1024)
    document = '{"a": [1, 2, {"b": "c"}], "a/b": {"~key": 5}}'
    parsed = manager.execute(OWNER, "json_processor", {"data": document, "operation": "parse"})
    assert parsed.output["value"]["a"][2]["b"] == "c"
    got = manager.execute(
        OWNER, "json_processor", {"data": document, "operation": "get", "pointer": "/a/2/b"}
    )
    assert got.output["value"] == "c"
    escaped = manager.execute(
        OWNER, "json_processor", {"data": document, "operation": "get", "pointer": "/a~1b/~0key"}
    )
    assert escaped.output["value"] == 5
    keys = manager.execute(OWNER, "json_processor", {"data": document, "operation": "keys"})
    assert keys.output["value"] == ["a", "a/b"]
    length = manager.execute(OWNER, "json_processor", {"data": "[1,2,3]", "operation": "length"})
    assert length.output["length"] == 3

    for bad in (
        '{"x": NaN}',
        '{"x": Infinity}',
        "{not json}",
        "[" * 80 + "]" * 80,
        '{"pad": "' + "x" * 2000 + '"}',
    ):
        operation = {"data": bad, "operation": "parse"}
        with pytest.raises(ToolValidationError):
            manager.execute(OWNER, "json_processor", operation)
    with pytest.raises(ToolValidationError):
        manager.execute(
            OWNER, "json_processor", {"data": "{}", "operation": "get", "pointer": "/missing"}
        )
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "json_processor", {"data": cyclic, "operation": "parse"})


def test_executor_validates_arguments_and_audits_failures(tmp_path: Path) -> None:
    _settings, manager = build_manager(tmp_path, tool_max_input_bytes=512)
    with pytest.raises(ToolValidationError) as excinfo:
        manager.execute(OWNER, "calculator", {"expression": "1+1", "extra": "smuggled"})
    details = excinfo.value.details
    assert details["audit_id"] > 0
    assert any(error["type"] == "extra_forbidden" for error in details["errors"])

    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "calculator", {"expression": 123})
    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "calculator", {"expression": "1" * 1000})
    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "calculator", ["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(ToolValidationError):
        manager.execute("", "calculator", {"expression": "1+1"})
    with pytest.raises(ToolValidationError):
        manager.execute("bad\x00owner", "calculator", {"expression": "1+1"})

    records = manager.list_audit(OWNER).records
    assert len(records) >= 3
    assert all(record.status == ToolStatus.VALIDATION_ERROR for record in records)


def test_timeout_is_enforced_and_later_calls_still_work(tmp_path: Path) -> None:
    class SlowInput(ToolInput):
        seconds: float = Field(gt=0, le=10)

    class SlowOutput(ToolOutput):
        done: bool

    def slow_handler(args: SlowInput, ctx: ToolContext) -> SlowOutput:
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            ctx.raise_if_cancelled()
            time.sleep(0.01)
        return SlowOutput(done=True)

    registry = build_default_registry()
    registry.register(
        make_tool(
            name="slow_probe",
            title="Slow probe",
            description="Test-only slow tool.",
            handler=slow_handler,
            input_model=SlowInput,
            output_model=SlowOutput,
            timeout_seconds=0.15,
        )
    )
    settings = make_settings(tmp_path)
    settings.ensure_directories()
    manager = ToolManager(settings, registry=registry)

    started = time.perf_counter()
    with pytest.raises(ToolTimeoutError) as excinfo:
        manager.execute(OWNER, "slow_probe", {"seconds": 3})
    elapsed = time.perf_counter() - started
    assert elapsed < 1.5
    assert excinfo.value.details["timeout_seconds"] == pytest.approx(0.15)
    records = manager.list_audit(OWNER).records
    assert records[0].status == ToolStatus.TIMEOUT
    assert records[0].error_code == "tool_timeout"

    quick = manager.execute(OWNER, "slow_probe", {"seconds": 0.01})
    assert quick.output["done"] is True


def test_output_validation_and_size_cap(tmp_path: Path) -> None:
    class BadOutput(ToolOutput):
        text: str

    class AnyInput(ToolInput):
        mode: str = "text"

    def huge_handler(args: AnyInput, ctx: ToolContext) -> Any:
        if args.mode == "not-a-model":
            return {"text": "oops"}
        return BadOutput(text="x" * 5000)

    registry = build_default_registry()
    registry.register(
        make_tool(
            name="bad_output",
            title="Bad output",
            description="Test-only tool with invalid output.",
            handler=huge_handler,
            input_model=AnyInput,
            output_model=BadOutput,
        )
    )
    settings = make_settings(tmp_path, tool_max_output_bytes=256)
    settings.ensure_directories()
    manager = ToolManager(settings, registry=registry)
    with pytest.raises(ToolOutputValidationError):
        manager.execute(OWNER, "bad_output", {"mode": "text"})
    with pytest.raises(ToolOutputValidationError):
        manager.execute(OWNER, "bad_output", {"mode": "not-a-model"})
    assert all(record.status == ToolStatus.ERROR for record in manager.list_audit(OWNER).records)


def test_permission_denial_and_reenable(tmp_path: Path) -> None:
    _settings, manager = build_manager(tmp_path)
    manager.update_permission(OWNER, "calculator", allowed=False)
    with pytest.raises(ToolPermissionDeniedError) as excinfo:
        manager.execute(OWNER, "calculator", {"expression": "1+1"})
    assert excinfo.value.code == "tool_permission_denied"
    assert manager.list_audit(OWNER).records[0].status == ToolStatus.DENIED
    # Denial is per owner: another owner is unaffected.
    assert manager.execute(OTHER, "calculator", {"expression": "1+1"}).output["result"] == 2.0

    manager.update_permission(OWNER, "calculator", allowed=True)
    assert manager.execute(OWNER, "calculator", {"expression": "1+1"}).output["result"] == 2.0


def test_approval_flow_is_single_use_and_owner_bound(tmp_path: Path) -> None:
    settings, manager = build_manager(tmp_path)
    tool_dir = settings.tool_files_directory
    (tool_dir / "notes.txt").write_text("Hello from an approved file.", encoding="utf-8")
    (tool_dir / "other.txt").write_text("Other file.", encoding="utf-8")

    with pytest.raises(ToolApprovalRequiredError) as first:
        manager.execute(OWNER, "document_reader", {"path": "notes.txt"})
    first_details = first.value.details
    assert first.value.http_status == 428
    assert first_details["reason"] == "approval_required"
    approval_id = first_details["approval_id"]
    assert manager.list_audit(OWNER).records[0].status == ToolStatus.APPROVAL_REQUIRED

    # Repeating the same call reuses the pending approval instead of creating spam.
    with pytest.raises(ToolApprovalRequiredError) as again:
        manager.execute(OWNER, "document_reader", {"path": "notes.txt"})
    assert again.value.details["approval_id"] == approval_id

    # Submitting the pending approval id does not bypass the owner decision.
    with pytest.raises(ToolApprovalRequiredError) as pending:
        manager.execute(OWNER, "document_reader", {"path": "notes.txt"}, approval_id=approval_id)
    assert pending.value.details["reason"] == "approval_pending"

    # Another owner cannot decide or use this approval.
    with pytest.raises(ToolNotFoundError):
        manager.decide_approval(OTHER, approval_id, approve=True)
    with pytest.raises(ToolApprovalRequiredError) as foreign:
        manager.execute(OTHER, "document_reader", {"path": "notes.txt"}, approval_id=approval_id)
    assert foreign.value.details["reason"] == "approval_not_found"

    decided = manager.decide_approval(OWNER, approval_id, approve=True)
    assert decided.status == ApprovalStatus.APPROVED

    # A different path cannot spend an approval granted for notes.txt.
    with pytest.raises(ToolApprovalRequiredError) as mismatch:
        manager.execute(OWNER, "document_reader", {"path": "other.txt"}, approval_id=approval_id)
    assert mismatch.value.details["reason"] == "approval_mismatch"

    result = manager.execute(
        OWNER, "document_reader", {"path": "notes.txt"}, approval_id=approval_id
    )
    assert result.output["text"] == "Hello from an approved file."
    assert result.output["truncated"] is False
    assert result.untrusted is True
    assert result.approval_id == approval_id

    # Single use: replaying the same approval is refused and asks for a new one.
    with pytest.raises(ToolApprovalRequiredError) as reused:
        manager.execute(OWNER, "document_reader", {"path": "notes.txt"}, approval_id=approval_id)
    assert reused.value.details["reason"] == "approval_already_used"
    assert reused.value.details["approval_id"] != approval_id


def test_denied_approval_blocks_execution(tmp_path: Path) -> None:
    settings, manager = build_manager(tmp_path)
    (settings.tool_files_directory / "notes.txt").write_text("secret", encoding="utf-8")
    with pytest.raises(ToolApprovalRequiredError) as first:
        manager.execute(OWNER, "document_reader", {"path": "notes.txt"})
    approval_id = first.value.details["approval_id"]
    denied = manager.decide_approval(OWNER, approval_id, approve=False)
    assert denied.status == ApprovalStatus.DENIED
    with pytest.raises(ToolPermissionDeniedError) as excinfo:
        manager.execute(OWNER, "document_reader", {"path": "notes.txt"}, approval_id=approval_id)
    assert excinfo.value.details["reason"] == "approval_denied"
    assert manager.list_audit(OWNER).records[0].status == ToolStatus.DENIED
    with pytest.raises(ToolPermissionDeniedError):
        manager.decide_approval(OWNER, approval_id, approve=True)


def test_approval_expires(tmp_path: Path) -> None:
    settings, manager = build_manager(tmp_path, tool_approval_ttl_seconds=0.05)
    (settings.tool_files_directory / "notes.txt").write_text("hello", encoding="utf-8")
    with pytest.raises(ToolApprovalRequiredError) as first:
        manager.execute(OWNER, "document_reader", {"path": "notes.txt"})
    approval_id = first.value.details["approval_id"]
    manager.decide_approval(OWNER, approval_id, approve=True)
    time.sleep(0.15)
    with pytest.raises(ToolApprovalRequiredError) as expired:
        manager.execute(OWNER, "document_reader", {"path": "notes.txt"}, approval_id=approval_id)
    assert expired.value.details["reason"] == "approval_expired"
    with pytest.raises(ToolPermissionDeniedError):
        manager.decide_approval(OWNER, approval_id, approve=True)


def test_owner_can_toggle_approval_requirement(tmp_path: Path) -> None:
    settings, manager = build_manager(tmp_path)
    (settings.tool_files_directory / "notes.txt").write_text("plain text", encoding="utf-8")
    manager.update_permission(OWNER, "document_reader", requires_approval=False)
    result = manager.execute(OWNER, "document_reader", {"path": "notes.txt"})
    assert result.output["text"] == "plain text"

    manager.update_permission(OWNER, "calculator", requires_approval=True)
    with pytest.raises(ToolApprovalRequiredError):
        manager.execute(OWNER, "calculator", {"expression": "1+1"})
    with pytest.raises(ToolValidationError):
        manager.update_permission(OWNER, "calculator")
    with pytest.raises(ToolNotFoundError):
        manager.update_permission(OWNER, "no_such_tool", allowed=False)


def test_directory_approval_flow(tmp_path: Path) -> None:
    settings, manager = build_manager(tmp_path)
    extra = tmp_path / "extra_docs"
    (extra / "docs").mkdir(parents=True)
    (extra / "docs" / "a.txt").write_text("outside default root", encoding="utf-8")

    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "file_metadata", {"path": "docs/a.txt"})

    with pytest.raises(ToolApprovalRequiredError) as first:
        manager.add_directory(OWNER, str(extra))
    approval_id = first.value.details["approval_id"]
    assert first.value.details["reason"] == "approval_required"

    # Approving a different path cannot be redeemed for this one.
    other = tmp_path / "other_dir"
    other.mkdir()
    manager.decide_approval(OWNER, approval_id, approve=True)
    with pytest.raises(ToolApprovalRequiredError) as mismatch:
        manager.add_directory(OWNER, str(other), approval_id=approval_id)
    assert mismatch.value.details["reason"] == "approval_mismatch"

    # The mismatch did not consume the approval granted for `extra`.
    record = manager.add_directory(OWNER, str(extra), approval_id=approval_id)
    assert record.path == str(extra.resolve())

    meta = manager.execute(OWNER, "file_metadata", {"path": "docs/a.txt"})
    assert meta.output["path"] == "docs/a.txt"
    assert meta.output["size_bytes"] == len("outside default root")

    with pytest.raises(ToolValidationError, match="already approved"):
        manager.add_directory(OWNER, str(extra))
    with pytest.raises(ToolValidationError):
        manager.add_directory(OWNER, str(Path(tmp_path.anchor)))
    with pytest.raises(ToolValidationError):
        manager.add_directory(OWNER, str(tmp_path / "missing-dir"))

    assert manager.remove_directory(OWNER, record.directory_id) is True
    with pytest.raises(ToolNotFoundError):
        manager.remove_directory(OWNER, record.directory_id)
    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "file_metadata", {"path": "docs/a.txt"})


def test_audit_records_are_owner_scoped_and_ordered(tmp_path: Path) -> None:
    _settings, manager = build_manager(tmp_path)
    ok = manager.execute(OWNER, "calculator", {"expression": "2+2"})
    with pytest.raises(ToolValidationError):
        manager.execute(OWNER, "calculator", {"expression": "1+"})
    records = manager.list_audit(OWNER, tool="calculator").records
    assert [record.status for record in records] == [
        ToolStatus.VALIDATION_ERROR,
        ToolStatus.SUCCESS,
    ]
    assert records[1].record_id == ok.audit_id
    assert records[1].output_bytes > 0
    assert records[1].arguments_preview == '{"expression":"2+2"}'
    assert len(records[1].arguments_digest) == 64
    assert manager.list_audit(OTHER).records == []
    with pytest.raises(ToolNotFoundError):
        manager.get_audit(OTHER, records[1].record_id)
    assert manager.get_audit(OWNER, records[1].record_id).record_id == records[1].record_id


def test_knowledge_search_is_owner_scoped(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    settings.ensure_directories()
    knowledge = make_knowledge_manager(tmp_path / "kb")
    knowledge.ingest(
        OWNER,
        "handbook.txt",
        b"MIE stores downloaded model files under LOCALAPPDATA in the models folder.",
    )
    manager = ToolManager(settings, knowledge=knowledge)
    alice = manager.execute(
        OWNER, "knowledge_search", {"query": "where are downloaded model files stored", "limit": 3}
    )
    assert alice.output["found"] is True
    assert alice.output["hits"]
    assert alice.output["hits"][0]["filename"] == "handbook.txt"
    assert alice.untrusted is True

    bob = manager.execute(
        OTHER, "knowledge_search", {"query": "where are downloaded model files stored", "limit": 3}
    )
    assert bob.output["found"] is False
    assert bob.output["hits"] == []


def test_knowledge_search_without_knowledge_base_reports_error(tmp_path: Path) -> None:
    _settings, manager = build_manager(tmp_path)
    with pytest.raises(ToolExecutionError, match="not available"):
        manager.execute(OWNER, "knowledge_search", {"query": "anything"})


def test_list_approvals_filters_by_status(tmp_path: Path) -> None:
    settings, manager = build_manager(tmp_path)
    (settings.tool_files_directory / "notes.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(ToolApprovalRequiredError):
        manager.execute(OWNER, "document_reader", {"path": "notes.txt"})
    listing = manager.list_approvals(OWNER)
    assert listing.count == 1
    assert listing.approvals[0].status == ApprovalStatus.PENDING
    assert listing.approvals[0].action == ApprovalAction.TOOL_CALL
    assert listing.approvals[0].tool == "document_reader"
    assert manager.list_approvals(OWNER, status=ApprovalStatus.APPROVED).count == 0
    assert manager.list_approvals(OTHER).count == 0
