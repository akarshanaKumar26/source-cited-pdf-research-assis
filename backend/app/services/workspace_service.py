"""Workspace persistence repository and application service."""

import secrets
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.errors import NotFoundPlatformError, PlatformError, PrivacyBoundaryError
from backend.app.database.session import (
    cleanup_workspace_storage_root,
    get_sqlite_session_factory,
    resolve_workspace_storage_root,
    validate_workspace_id,
)
from backend.app.models.workspace import WorkspaceRecord
from backend.app.schemas.contracts import WorkspacePrivacyMode
from backend.app.schemas.workspace import (
    WorkspaceCreateRequest,
    WorkspaceResponse,
    WorkspaceUpdateRequest,
)


def _to_response(record: WorkspaceRecord) -> WorkspaceResponse:
    """Map ORM record to public WorkspaceResponse without internal paths."""
    privacy_mode: WorkspacePrivacyMode = (
        "cloud_synced" if record.privacy_mode == "cloud_synced" else "local_private"
    )
    return WorkspaceResponse(
        contract_version="1.0.0",
        workspace_id=record.workspace_id,
        name=record.name,
        description=record.description,
        privacy_mode=privacy_mode,
        sync_consent_granted=record.sync_consent_granted,
        sync_consent_timestamp=record.sync_consent_timestamp,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


class WorkspaceRepository(Protocol):
    """Abstract workspace persistence boundary."""

    def create(self, payload: WorkspaceCreateRequest) -> WorkspaceResponse: ...
    def list_all(self) -> list[WorkspaceResponse]: ...
    def get(self, workspace_id: str) -> WorkspaceResponse: ...
    def update(self, workspace_id: str, payload: WorkspaceUpdateRequest) -> WorkspaceResponse: ...


class SQLiteWorkspaceRepository:
    """SQLite-backed workspace repository with isolated local directory provisioning."""

    def __init__(self, session_factory: sessionmaker[Session], storage_root: str) -> None:
        self._session_factory = session_factory
        self._storage_root = storage_root

    def create(self, payload: WorkspaceCreateRequest) -> WorkspaceResponse:
        if payload.privacy_mode != "local_private":
            raise PrivacyBoundaryError(
                "Only local_private workspaces are enabled in Phase 2-A.",
                error_code="CLOUD_SYNC_NOT_ENABLED",
            )

        workspace_id = f"ws_{secrets.token_hex(12)}"
        try:
            resolve_workspace_storage_root(self._storage_root, workspace_id)
        except OSError as exc:
            raise PlatformError(
                error_code="STORAGE_PROVISIONING_FAILED",
                message="Unable to provision isolated workspace storage.",
                status_code=500,
            ) from exc

        now = datetime.now(UTC)

        record = WorkspaceRecord(
            workspace_id=workspace_id,
            name=payload.name,
            description=payload.description,
            privacy_mode="local_private",
            sync_consent_granted=False,
            sync_consent_timestamp=None,
            created_at=now,
            updated_at=now,
        )
        try:
            with self._session_factory() as session:
                session.add(record)
                session.commit()
                session.refresh(record)
                return _to_response(record)
        except Exception as exc:
            cleanup_workspace_storage_root(self._storage_root, workspace_id)
            raise PlatformError(
                error_code="WORKSPACE_PERSISTENCE_FAILED",
                message="Unable to persist workspace metadata.",
                status_code=500,
            ) from exc

    def list_all(self) -> list[WorkspaceResponse]:
        with self._session_factory() as session:
            rows = session.scalars(
                select(WorkspaceRecord).order_by(WorkspaceRecord.created_at.desc())
            ).all()
            return [_to_response(row) for row in rows]

    def get(self, workspace_id: str) -> WorkspaceResponse:
        safe_id = validate_workspace_id(workspace_id)
        with self._session_factory() as session:
            record = session.get(WorkspaceRecord, safe_id)
            if record is None:
                raise NotFoundPlatformError(
                    "Workspace not found.",
                    error_code="WORKSPACE_NOT_FOUND",
                )
            return _to_response(record)

    def update(self, workspace_id: str, payload: WorkspaceUpdateRequest) -> WorkspaceResponse:
        safe_id = validate_workspace_id(workspace_id)
        with self._session_factory() as session:
            record = session.get(WorkspaceRecord, safe_id)
            if record is None:
                raise NotFoundPlatformError(
                    "Workspace not found.",
                    error_code="WORKSPACE_NOT_FOUND",
                )
            if payload.name is not None:
                record.name = payload.name
            if "description" in payload.model_fields_set:
                record.description = payload.description
            record.updated_at = datetime.now(UTC)
            session.commit()
            session.refresh(record)
            return _to_response(record)


class WorkspaceService:
    """Application service coordinating workspace lifecycle operations."""

    def __init__(self, repository: WorkspaceRepository) -> None:
        self._repository = repository

    def create_workspace(self, payload: WorkspaceCreateRequest) -> WorkspaceResponse:
        return self._repository.create(payload)

    def list_workspaces(self) -> list[WorkspaceResponse]:
        return self._repository.list_all()

    def get_workspace(self, workspace_id: str) -> WorkspaceResponse:
        return self._repository.get(workspace_id)

    def update_workspace(
        self, workspace_id: str, payload: WorkspaceUpdateRequest
    ) -> WorkspaceResponse:
        return self._repository.update(workspace_id, payload)


def build_sqlite_workspace_service(sqlite_path: str, storage_root: str) -> WorkspaceService:
    """Construct a WorkspaceService backed by SQLite and isolated local storage."""
    session_factory = get_sqlite_session_factory(sqlite_path)
    repository = SQLiteWorkspaceRepository(session_factory, storage_root=storage_root)
    return WorkspaceService(repository)
