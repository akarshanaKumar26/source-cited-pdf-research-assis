"""Typed Pydantic schemas for workspace management (Phase 2-A)."""

from datetime import datetime

from pydantic import Field, field_validator, model_validator

from backend.app.schemas.contracts import (
    ContractModel,
    ContractVersion,
    WorkspacePrivacyMode,
)


class WorkspaceCreateRequest(ContractModel):
    """Request payload for creating an isolated workspace."""

    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    privacy_mode: WorkspacePrivacyMode = "local_private"

    @field_validator("name")
    @classmethod
    def validate_non_blank_name(cls, value: str) -> str:
        """Strip and reject whitespace-only workspace names."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Workspace name must not be blank.")
        return cleaned

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str | None) -> str | None:
        """Strip optional description and normalize empty strings to None."""
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class WorkspaceUpdateRequest(ContractModel):
    """Request payload for renaming or updating workspace metadata."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)

    @field_validator("name")
    @classmethod
    def validate_non_blank_name(cls, value: str | None) -> str | None:
        """Strip and reject whitespace-only workspace names when provided."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Workspace name must not be blank.")
        return cleaned

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str | None) -> str | None:
        """Strip optional description when provided."""
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def require_at_least_one_field(self) -> "WorkspaceUpdateRequest":
        """Ensure update payload specifies at least one field to modify."""
        if self.name is None and "description" not in self.model_fields_set:
            raise ValueError("At least one of 'name' or 'description' must be provided.")
        return self


class WorkspaceResponse(ContractModel):
    """Public workspace metadata response (excludes internal filesystem paths)."""

    contract_version: ContractVersion = "1.0.0"
    workspace_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str | None = None
    privacy_mode: WorkspacePrivacyMode
    sync_consent_granted: bool
    sync_consent_timestamp: datetime | None = None
    created_at: datetime
    updated_at: datetime


class WorkspaceListResponse(ContractModel):
    """List of available workspaces."""

    workspaces: list[WorkspaceResponse]
    total: int = Field(ge=0)
