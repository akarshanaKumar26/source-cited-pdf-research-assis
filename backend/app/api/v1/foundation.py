"""Phase 1 foundation routes for contract validation, test adapter preview, and privacy boundaries."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field

from backend.app.core.config import Settings
from backend.app.core.dependencies import get_app_settings, get_intelligence_adapter
from backend.app.schemas.contracts import (
    AnswerResponse,
    QuestionRequest,
    WorkspacePrivacyConfig,
    WorkspacePrivacyMode,
)
from backend.app.services.intelligence_boundary import IntelligenceAdapter
from backend.app.synchronization.privacy_boundary import resolve_runtime_target

router = APIRouter(tags=["foundation"])


class RuntimeBoundaryResponse(BaseModel):
    """Describes active runtime mode, privacy defaults, and intelligence adapter status."""

    phase: str
    runtime_mode: WorkspacePrivacyMode
    default_privacy_mode: WorkspacePrivacyMode
    local_runtime_url: str
    cloud_api_configured: bool
    intelligence_provider: str
    intelligence_is_mock: bool
    intelligence_status: str


class QuestionValidationResponse(BaseModel):
    """Confirms a QuestionRequest conforms to the v1.0.0 contract and privacy rules."""

    valid: bool
    contract_version: str
    query_id: str
    workspace_id: str
    privacy_mode: WorkspacePrivacyMode
    resolved_target_url: str


class PrivacyRoutingCheckRequest(BaseModel):
    """Request payload for verifying workspace privacy routing rules."""

    model_config = ConfigDict(extra="forbid")

    privacy_config: WorkspacePrivacyConfig
    target_url: str | None = Field(default=None, min_length=1)


class PrivacyRoutingCheckResponse(BaseModel):
    """Result of privacy routing validation."""

    allowed: bool
    privacy_mode: WorkspacePrivacyMode
    resolved_target_url: str
    is_local_only: bool


@router.get(
    "/runtime/boundary",
    response_model=RuntimeBoundaryResponse,
    summary="Inspect runtime and intelligence adapter boundary",
)
async def get_runtime_boundary(
    settings: Annotated[Settings, Depends(get_app_settings)],
    adapter: Annotated[IntelligenceAdapter, Depends(get_intelligence_adapter)],
) -> RuntimeBoundaryResponse:
    """Report active runtime privacy boundaries and honest intelligence adapter state."""
    health = await adapter.health_check()
    return RuntimeBoundaryResponse(
        phase=settings.app_phase,
        runtime_mode=settings.runtime_mode,
        default_privacy_mode=settings.default_privacy_mode,
        local_runtime_url=settings.local_runtime_url,
        cloud_api_configured=bool(settings.cloud_api_base_url),
        intelligence_provider=adapter.provider_name,
        intelligence_is_mock=adapter.is_mock,
        intelligence_status=str(health.get("status", "unknown")),
    )


@router.post(
    "/questions/validate",
    response_model=QuestionValidationResponse,
    summary="Validate a v1.0.0 QuestionRequest and privacy boundary",
)
async def validate_question_request(
    payload: QuestionRequest,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> QuestionValidationResponse:
    """Validate QuestionRequest schema compliance and local_private routing rules."""
    privacy_config = WorkspacePrivacyConfig(
        workspace_id=payload.workspace_id,
        privacy_mode=payload.privacy_mode,
        sync_consent_granted=False,
        sync_consent_timestamp=None,
    )
    if payload.privacy_mode == "cloud_synced":
        # Validation-only check: cloud_synced routing requires explicit consent in real flows.
        resolved_url = settings.cloud_api_base_url or "unconfigured://cloud"
    else:
        decision = resolve_runtime_target(privacy_config, settings)
        resolved_url = decision.target_base_url

    return QuestionValidationResponse(
        valid=True,
        contract_version=payload.contract_version,
        query_id=payload.query_id,
        workspace_id=payload.workspace_id,
        privacy_mode=payload.privacy_mode,
        resolved_target_url=resolved_url,
    )


@router.post(
    "/questions/preview",
    response_model=AnswerResponse,
    response_model_exclude_none=True,
    summary="Execute question preview through configured intelligence adapter",
)
async def preview_question(
    payload: QuestionRequest,
    response: Response,
    adapter: Annotated[IntelligenceAdapter, Depends(get_intelligence_adapter)],
) -> AnswerResponse:
    """Route QuestionRequest through the active IntelligenceAdapter (503 if unconfigured)."""
    answer = await adapter.answer_question(payload)
    response.headers["X-Intelligence-Provider"] = adapter.provider_name
    response.headers["X-Intelligence-Is-Mock"] = str(adapter.is_mock).lower()
    return answer


@router.post(
    "/privacy/validate-routing",
    response_model=PrivacyRoutingCheckResponse,
    summary="Validate workspace privacy routing rules",
)
async def validate_privacy_routing(
    payload: PrivacyRoutingCheckRequest,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> PrivacyRoutingCheckResponse:
    """Enforce local_private localhost-only and cloud_synced consent routing rules."""
    decision = resolve_runtime_target(
        payload.privacy_config,
        settings,
        requested_target_url=payload.target_url,
    )
    return PrivacyRoutingCheckResponse(
        allowed=True,
        privacy_mode=decision.privacy_mode,
        resolved_target_url=decision.target_base_url,
        is_local_only=decision.is_local_only,
    )
