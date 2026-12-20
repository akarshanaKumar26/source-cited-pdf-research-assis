"""Version 1 status endpoint reporting honest Phase 1 capabilities."""

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from backend.app.core.config import Settings
from backend.app.core.dependencies import get_app_settings, get_intelligence_adapter
from backend.app.services.intelligence_boundary import IntelligenceAdapter

router = APIRouter(tags=["status"])


class CapabilityStatus(BaseModel):
    """Status of a planned or implemented system capability."""

    implemented: bool
    status: str


class StatusResponse(BaseModel):
    """Backend status payload."""

    service: str
    version: str
    environment: str
    phase: str
    default_privacy_mode: str
    intelligence_provider: str
    intelligence_is_mock: bool
    capabilities: dict[str, CapabilityStatus]


@router.get("/status", response_model=StatusResponse, summary="Get application development status")
async def get_status(
    settings: Annotated[Settings, Depends(get_app_settings)],
    adapter: Annotated[IntelligenceAdapter, Depends(get_intelligence_adapter)],
) -> StatusResponse:
    """Return the current development phase and honest capability availability."""
    adapter_health = await adapter.health_check()
    return StatusResponse(
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        phase=settings.app_phase,
        default_privacy_mode=settings.default_privacy_mode,
        intelligence_provider=adapter.provider_name,
        intelligence_is_mock=adapter.is_mock,
        capabilities={
            "api_foundation": CapabilityStatus(implemented=True, status="operational"),
            "contract_validation": CapabilityStatus(implemented=True, status="operational"),
            "intelligence_adapter": CapabilityStatus(
                implemented=adapter.is_mock,
                status=str(adapter_health.get("status", "not_implemented")),
            ),
            "authentication": CapabilityStatus(implemented=False, status="not_implemented"),
            "pdf_ingestion": CapabilityStatus(implemented=False, status="not_implemented"),
            "retrieval": CapabilityStatus(implemented=False, status="not_implemented"),
            "llm_inference": CapabilityStatus(implemented=False, status="not_implemented"),
            "claim_verification": CapabilityStatus(implemented=False, status="not_implemented"),
            "database_persistence": CapabilityStatus(
                implemented=True, status="sqlite_workspaces_operational"
            ),
        },
    )
