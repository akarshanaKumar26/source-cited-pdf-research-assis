"""Version 1 status endpoint reporting truthful platform capabilities."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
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
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
    adapter: Annotated[IntelligenceAdapter, Depends(get_intelligence_adapter)],
) -> StatusResponse:
    """Return the current development phase and honest capability availability."""
    adapter_health = await adapter.health_check()
    runner = getattr(request.app.state, "job_runner", None)
    if runner is not None and hasattr(runner, "runtime_state"):
        bg_implemented = True
        bg_status = str(runner.runtime_state())
    else:
        bg_implemented = False
        bg_status = "local_single_worker_unavailable"
    idx_mgr = getattr(request.app.state, "index_manager", None)
    if idx_mgr is not None and hasattr(idx_mgr, "is_available"):
        idx_implemented = bool(idx_mgr.is_available())
        idx_status = "available" if idx_implemented else "backend_unconfigured"
    else:
        idx_implemented = False
        idx_status = "unavailable"
    qa_runner = getattr(request.app.state, "qa_runner", None)
    if qa_runner is not None and hasattr(qa_runner, "is_available"):
        qa_implemented = bool(qa_runner.is_available())
        qa_status = "available" if qa_implemented else "unavailable"
    else:
        qa_implemented = False
        qa_status = "unavailable"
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
            "authentication": CapabilityStatus(
                implemented=True, status="local_session_operational"
            ),
            "cloud_authentication": CapabilityStatus(
                implemented=False, status="not_implemented"
            ),
            "cloud_sync": CapabilityStatus(implemented=False, status="not_enabled"),
            "workspaces": CapabilityStatus(
                implemented=True, status="local_private_operational"
            ),
            "documents": CapabilityStatus(
                implemented=True, status="local_upload_and_storage_operational"
            ),
            "pdf_content": CapabilityStatus(
                implemented=True, status="authenticated_local_streaming_operational"
            ),
            "processing_jobs": CapabilityStatus(
                implemented=True, status="metadata_and_transitions_operational"
            ),
            "background_processing": CapabilityStatus(
                implemented=bg_implemented, status=bg_status
            ),
            "extraction_persistence": CapabilityStatus(
                implemented=True, status="sqlite_pages_and_chunks_operational"
            ),
            "index_manager": CapabilityStatus(
                implemented=idx_implemented, status=idx_status
            ),
            "qa_runner": CapabilityStatus(
                implemented=qa_implemented, status=qa_status
            ),
            "conversations": CapabilityStatus(
                implemented=True, status="local_persistence_and_api_operational"
            ),
            "pdf_ingestion": CapabilityStatus(implemented=False, status="not_implemented"),
            "question_answering": CapabilityStatus(implemented=False, status="not_implemented"),
            "retrieval": CapabilityStatus(implemented=False, status="not_implemented"),
            "llm_inference": CapabilityStatus(implemented=False, status="not_implemented"),
            "claim_verification": CapabilityStatus(implemented=False, status="not_implemented"),
            "evidence_authorization": CapabilityStatus(
                implemented=False, status="not_implemented"
            ),
            "database_persistence": CapabilityStatus(
                implemented=True, status="sqlite_local_operational"
            ),
        },
    )
