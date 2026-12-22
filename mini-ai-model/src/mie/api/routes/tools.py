"""Tool routes: registry, execution, approvals, permissions, directories and audit.

Every route is owner-scoped: approvals and audit rows of one owner are invisible
to another owner. Sensitive calls return 428 with an ``approval_id`` the owner
must approve before retrying the exact same call.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request, status

from mie.tools.manager import ToolManager
from mie.tools.schemas import (
    ApprovalDecisionRequest,
    ApprovalList,
    ApprovalRecord,
    ApprovalStatus,
    AuditPage,
    AuditRecord,
    DirectoryAddRequest,
    DirectoryList,
    DirectoryRecord,
    OwnerPermissions,
    PermissionUpdateRequest,
    ToolExecuteRequest,
    ToolResult,
    ToolSpecInfo,
)

router = APIRouter(prefix="/api/v1/tools", tags=["tools"])


def _tools(request: Request) -> ToolManager:
    return request.app.state.tools


@router.get("", response_model=list[ToolSpecInfo])
def list_tools(request: Request) -> list[ToolSpecInfo]:
    return _tools(request).list_tools()


@router.get("/approvals", response_model=ApprovalList)
def list_approvals(
    request: Request,
    owner_id: str,
    status_filter: Annotated[ApprovalStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ApprovalList:
    return _tools(request).list_approvals(owner_id, status=status_filter, limit=limit)


@router.post("/approvals/{approval_id}/decision", response_model=ApprovalRecord)
def decide_approval(
    approval_id: str, body: ApprovalDecisionRequest, request: Request
) -> ApprovalRecord:
    return _tools(request).decide_approval(body.owner_id, approval_id, approve=body.approve)


@router.get("/audit", response_model=AuditPage)
def list_audit(
    request: Request,
    owner_id: str,
    tool: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AuditPage:
    return _tools(request).list_audit(owner_id, tool=tool, limit=limit, offset=offset)


@router.get("/audit/{record_id}", response_model=AuditRecord)
def get_audit(record_id: int, request: Request, owner_id: str) -> AuditRecord:
    return _tools(request).get_audit(owner_id, record_id)


@router.get("/permissions", response_model=OwnerPermissions)
def get_permissions(request: Request, owner_id: str) -> OwnerPermissions:
    return _tools(request).owner_permissions(owner_id)


@router.put("/permissions", response_model=OwnerPermissions)
def update_permissions(body: PermissionUpdateRequest, request: Request) -> OwnerPermissions:
    return _tools(request).update_permission(
        body.owner_id,
        body.tool,
        allowed=body.allowed,
        requires_approval=body.requires_approval,
    )


@router.get("/directories", response_model=DirectoryList)
def list_directories(request: Request, owner_id: str) -> DirectoryList:
    return _tools(request).list_directories(owner_id)


@router.post("/directories", response_model=DirectoryRecord, status_code=status.HTTP_201_CREATED)
def add_directory(body: DirectoryAddRequest, request: Request) -> DirectoryRecord:
    return _tools(request).add_directory(body.owner_id, body.path, approval_id=body.approval_id)


@router.delete("/directories/{directory_id}")
def remove_directory(directory_id: str, request: Request, owner_id: str) -> dict[str, bool]:
    return {"removed": _tools(request).remove_directory(owner_id, directory_id)}


@router.get("/{tool_name}", response_model=ToolSpecInfo)
def get_tool(tool_name: str, request: Request) -> ToolSpecInfo:
    return _tools(request).get_tool(tool_name)


@router.post("/{tool_name}/execute", response_model=ToolResult)
def execute_tool(tool_name: str, body: ToolExecuteRequest, request: Request) -> ToolResult:
    return _tools(request).execute_request(body, tool_name)
