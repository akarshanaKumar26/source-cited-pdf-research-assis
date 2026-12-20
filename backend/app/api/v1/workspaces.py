"""Version 1 workspace management endpoints (Phase 2-A)."""

from typing import Annotated

from fastapi import APIRouter, Depends, status

from backend.app.core.dependencies import get_workspace_service, require_local_session
from backend.app.schemas.workspace import (
    WorkspaceCreateRequest,
    WorkspaceListResponse,
    WorkspaceResponse,
    WorkspaceUpdateRequest,
)
from backend.app.services.workspace_service import WorkspaceService

router = APIRouter(
    prefix="/workspaces",
    tags=["workspaces"],
    dependencies=[Depends(require_local_session)],
)


@router.post(
    "",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new isolated workspace",
)
async def create_workspace(
    payload: WorkspaceCreateRequest,
    service: Annotated[WorkspaceService, Depends(get_workspace_service)],
) -> WorkspaceResponse:
    """Create a local_private workspace with an opaque identifier."""
    return service.create_workspace(payload)


@router.get(
    "",
    response_model=WorkspaceListResponse,
    summary="List available workspaces",
)
async def list_workspaces(
    service: Annotated[WorkspaceService, Depends(get_workspace_service)],
) -> WorkspaceListResponse:
    """List persisted workspaces ordered by creation time descending."""
    items = service.list_workspaces()
    return WorkspaceListResponse(workspaces=items, total=len(items))


@router.get(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    summary="Retrieve a workspace by identifier",
)
async def get_workspace(
    workspace_id: str,
    service: Annotated[WorkspaceService, Depends(get_workspace_service)],
) -> WorkspaceResponse:
    """Retrieve a single workspace after validating its identifier."""
    return service.get_workspace(workspace_id)


@router.patch(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    summary="Rename or update workspace metadata",
)
async def update_workspace(
    workspace_id: str,
    payload: WorkspaceUpdateRequest,
    service: Annotated[WorkspaceService, Depends(get_workspace_service)],
) -> WorkspaceResponse:
    """Update workspace name or description."""
    return service.update_workspace(workspace_id, payload)
