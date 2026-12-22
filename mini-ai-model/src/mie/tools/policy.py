"""Owner-scoped permission policy for tools and approved directories.

Defaults are explicit: every built-in tool is allowed unless the owner denies
it, ``document_reader`` additionally needs approval, and file tools may only
touch the configured global directories plus directories the owner explicitly
approved. Network and shell access are not features of any tool and are
reported as disabled.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath

from mie.core.exceptions import ToolPermissionDeniedError, ToolValidationError
from mie.tools.registry import ToolRegistry
from mie.tools.schemas import (
    DirectoryList,
    DirectoryRecord,
    OwnerPermissions,
    ToolPermissionRecord,
    validate_owner_id,
)
from mie.tools.store import SQLiteToolStore


@dataclass(frozen=True)
class PermissionDecision:
    allowed: bool
    requires_approval: bool


def normalise_directory(path: str | os.PathLike[str]) -> Path:
    """Resolve and validate a directory an owner wants to approve."""
    raw = str(path).strip()
    if not raw or len(raw) > 1024:
        raise ToolValidationError("Directory path must be between 1 and 1024 characters")
    if "\x00" in raw:
        raise ToolValidationError("Directory path must not contain NUL bytes")
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        raise ToolValidationError("Approved directories must be absolute paths")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ToolValidationError("Directory does not exist or is not accessible") from exc
    if not resolved.is_dir():
        raise ToolValidationError("Approved path must be a directory")
    windows = PureWindowsPath(str(resolved))
    if resolved.parent == resolved or (windows.anchor and len(windows.parts) <= 1):
        raise ToolValidationError("The filesystem root cannot be an approved directory")
    return resolved


def is_within(child: Path, root: Path) -> bool:
    """True when ``child`` resolves inside ``root`` (symlinks followed)."""
    try:
        child_real = child.resolve()
        root_real = root.resolve()
    except OSError:
        return False
    try:
        child_real.relative_to(root_real)
    except ValueError:
        return False
    return True


class PermissionManager:
    def __init__(
        self,
        store: SQLiteToolStore,
        registry: ToolRegistry,
        global_directories: list[Path],
    ) -> None:
        self.store = store
        self.registry = registry
        self.global_directories = [Path(item).expanduser().resolve() for item in global_directories]

    def effective(self, owner_id: str, tool_name: str) -> PermissionDecision:
        spec = self.registry.require(tool_name)
        stored = self.store.get_permission(owner_id, tool_name)
        allowed = stored["allowed"] if stored is not None else True
        requires = (
            stored["requires_approval"]
            if stored is not None and stored["requires_approval"] is not None
            else spec.requires_approval
        )
        return PermissionDecision(allowed=allowed, requires_approval=requires)

    def check(self, owner_id: str, tool_name: str) -> PermissionDecision:
        decision = self.effective(owner_id, tool_name)
        if not decision.allowed:
            raise ToolPermissionDeniedError(
                f"Tool '{tool_name}' is disabled for this owner", tool=tool_name
            )
        return decision

    def owner_permissions(self, owner_id: str) -> OwnerPermissions:
        owner = validate_owner_id(owner_id)
        tools: list[ToolPermissionRecord] = []
        for tool in self.registry.list_tools():
            decision = self.effective(owner, tool.name)
            tools.append(
                ToolPermissionRecord(
                    tool=tool.name,
                    allowed=decision.allowed,
                    requires_approval=decision.requires_approval,
                    default_allowed=True,
                    default_requires_approval=tool.requires_approval,
                )
            )
        return OwnerPermissions(
            owner_id=owner,
            tools=tools,
            allowed_directories=self.allowed_directory_strings(owner),
            network_access=False,
            shell_access=False,
        )

    def update_permission(
        self,
        owner_id: str,
        tool_name: str,
        *,
        allowed: bool | None = None,
        requires_approval: bool | None = None,
    ) -> PermissionDecision:
        owner = validate_owner_id(owner_id)
        self.registry.require(tool_name)
        if allowed is None and requires_approval is None:
            raise ToolValidationError("Provide at least one of 'allowed' or 'requires_approval'")
        current = self.effective(owner, tool_name)
        new_allowed = current.allowed if allowed is None else allowed
        new_requires = current.requires_approval if requires_approval is None else requires_approval
        self.store.set_permission(
            owner,
            tool_name,
            new_allowed,
            new_requires,
            datetime.now(UTC),
        )
        return PermissionDecision(allowed=new_allowed, requires_approval=new_requires)

    def allowed_directories(self, owner_id: str) -> list[Path]:
        """Global directory plus the owner's explicitly approved directories."""
        roots: list[Path] = []
        seen: set[str] = set()
        candidates = [*self.global_directories]
        for record in self.store.list_directories(owner_id):
            candidates.append(Path(record.path))
        for candidate in candidates:
            try:
                resolved = candidate.resolve(strict=True)
            except OSError:
                continue
            if not resolved.is_dir():
                continue
            key = os.path.normcase(str(resolved))
            if key in seen:
                continue
            seen.add(key)
            roots.append(resolved)
        return roots

    def allowed_directory_strings(self, owner_id: str) -> list[str]:
        return [str(path) for path in self.allowed_directories(owner_id)]

    def list_directories(self, owner_id: str) -> DirectoryList:
        owner = validate_owner_id(owner_id)
        records = self.store.list_directories(owner)
        return DirectoryList(
            count=len(records),
            global_directories=[str(path) for path in self.global_directories],
            directories=records,
        )

    def add_directory(self, owner_id: str, resolved: Path) -> DirectoryRecord:
        owner = validate_owner_id(owner_id)
        path_str = str(resolved)
        if self.store.directory_exists(owner, path_str):
            raise ToolValidationError("Directory is already approved for this owner")
        return self.store.add_directory(owner, path_str, datetime.now(UTC))

    def remove_directory(self, owner_id: str, directory_id: str) -> bool:
        owner = validate_owner_id(owner_id)
        return self.store.delete_directory(owner, directory_id)
