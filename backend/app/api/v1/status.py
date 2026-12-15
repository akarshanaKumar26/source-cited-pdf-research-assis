"""Version 1 status endpoint reporting honest Phase 0 capabilities."""

from fastapi import APIRouter
from pydantic import BaseModel

from backend.app.core.config import get_settings

router = APIRouter(tags=["status"])


class CapabilityStatus(BaseModel):
    """Status of a planned or implemented system capability."""

    implemented: bool
    status: str


class StatusResponse(BaseModel):
    """Phase 0 backend status payload."""

    service: str
    version: str
    environment: str
    phase: str
    default_privacy_mode: str
    capabilities: dict[str, CapabilityStatus]


@router.get("/status", response_model=StatusResponse, summary="Get application development status")
async def get_status() -> StatusResponse:
    """Return the current development phase and honest capability availability."""
    settings = get_settings()
    return StatusResponse(
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        phase=settings.app_phase,
        default_privacy_mode=settings.default_privacy_mode,
        capabilities={
            "api_foundation": CapabilityStatus(implemented=True, status="operational"),
            "authentication": CapabilityStatus(implemented=False, status="not_implemented"),
            "pdf_ingestion": CapabilityStatus(implemented=False, status="not_implemented"),
            "retrieval": CapabilityStatus(implemented=False, status="not_implemented"),
            "llm_inference": CapabilityStatus(implemented=False, status="not_implemented"),
            "claim_verification": CapabilityStatus(implemented=False, status="not_implemented"),
            "database_persistence": CapabilityStatus(implemented=False, status="not_implemented"),
        },
    )
