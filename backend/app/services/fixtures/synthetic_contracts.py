"""Synthetic v1.0.0 contract-conforming fixtures for the deterministic test adapter.

TEST-ONLY FIXTURES: These do NOT represent real AI inference, retrieval, or verification.
"""

from datetime import UTC, datetime

from backend.app.schemas.contracts import (
    AnswerResponse,
    CitationReference,
    ErrorResponse,
    EvidenceReference,
    GeneratedClaim,
    LatencyMs,
    ModelMetadata,
    ProcessingJob,
    QuestionRequest,
    VerificationResult,
)

FIXED_TIMESTAMP = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)

SYNTHETIC_MODEL_METADATA = ModelMetadata(
    generator_model_id="deterministic-test-generator-v1",
    verifier_model_id="deterministic-test-verifier-v1",
    embedding_model_id="deterministic-test-embedder-v1",
    prompt_version="test-fixture-v1",
)

SYNTHETIC_LATENCY = LatencyMs(
    retrieval_ms=1.0,
    generation_ms=1.0,
    verification_ms=1.0,
    total_ms=3.0,
)


def build_successful_answer(request: QuestionRequest) -> tuple[AnswerResponse, set[str]]:
    """Build a synthetic 'answered' response with verified citations."""
    ev_1 = EvidenceReference(
        evidence_id="ev_synth_001",
        document_id="doc_synth_001",
        document_version=1,
        chunk_id="chk_synth_001",
        page_number=2,
        original_text=(
            "Synthetic fixture excerpt: Claim-level verification checks each atomic claim "
            "against server-resolved evidence before user presentation."
        ),
    )
    claim_1 = GeneratedClaim(
        claim_id="clm_synth_001",
        claim_text="Claim-level verification checks each atomic claim against resolved evidence.",
        cited_evidence_ids=["ev_synth_001"],
    )
    ver_1 = VerificationResult(
        claim_id="clm_synth_001",
        state="supported",
        evidence_ids_valid=True,
        checked_evidence_ids=["ev_synth_001"],
        verifier_model_id="deterministic-test-verifier-v1",
        verification_latency_ms=1.0,
        verifier_failed=False,
        rationale="Synthetic test fixture: supported.",
    )
    cit_1 = CitationReference(
        citation_index=1,
        claim_id="clm_synth_001",
        evidence=ev_1,
    )
    response = AnswerResponse(
        query_id=request.query_id,
        workspace_id=request.workspace_id,
        privacy_mode=request.privacy_mode,
        answer_outcome="answered",
        abstained=False,
        abstention_reason=None,
        abstention_detail=None,
        answer_text=(
            "[TEST FIXTURE] Claim-level verification checks each atomic claim against "
            "resolved evidence [1]."
        ),
        raw_claims_count=1,
        retained_claims=[claim_1],
        verifications=[ver_1],
        citations=[cit_1],
        model_metadata=SYNTHETIC_MODEL_METADATA,
        latency_ms=SYNTHETIC_LATENCY,
    )
    return response, {"ev_synth_001"}


def build_partial_answer(request: QuestionRequest) -> tuple[AnswerResponse, set[str]]:
    """Build a synthetic 'partially_answered' response where one claim is filtered out."""
    ev_1 = EvidenceReference(
        evidence_id="ev_synth_002",
        document_id="doc_synth_001",
        document_version=1,
        chunk_id="chk_synth_002",
        page_number=4,
        original_text="Synthetic fixture excerpt: Local-private mode stores PDFs and SQLite metadata on-device.",
    )
    claim_supported = GeneratedClaim(
        claim_id="clm_synth_supported",
        claim_text="Local-private mode stores PDFs and metadata on-device.",
        cited_evidence_ids=["ev_synth_002"],
    )
    ver_supported = VerificationResult(
        claim_id="clm_synth_supported",
        state="supported",
        evidence_ids_valid=True,
        checked_evidence_ids=["ev_synth_002"],
        verifier_model_id="deterministic-test-verifier-v1",
        verification_latency_ms=1.0,
        verifier_failed=False,
        rationale="Synthetic test fixture: supported.",
    )
    ver_dropped = VerificationResult(
        claim_id="clm_synth_dropped",
        state="insufficient",
        evidence_ids_valid=True,
        checked_evidence_ids=["ev_synth_002"],
        verifier_model_id="deterministic-test-verifier-v1",
        verification_latency_ms=1.0,
        verifier_failed=False,
        rationale="Synthetic test fixture: dropped due to insufficient evidence.",
    )
    cit_1 = CitationReference(
        citation_index=1,
        claim_id="clm_synth_supported",
        evidence=ev_1,
    )
    response = AnswerResponse(
        query_id=request.query_id,
        workspace_id=request.workspace_id,
        privacy_mode=request.privacy_mode,
        answer_outcome="partially_answered",
        abstained=False,
        abstention_reason=None,
        abstention_detail=None,
        answer_text=(
            "[TEST FIXTURE — PARTIAL] Local-private mode stores PDFs and metadata on-device [1]. "
            "Unsupported parts of the question were omitted."
        ),
        raw_claims_count=2,
        retained_claims=[claim_supported],
        verifications=[ver_supported, ver_dropped],
        citations=[cit_1],
        model_metadata=SYNTHETIC_MODEL_METADATA,
        latency_ms=SYNTHETIC_LATENCY,
    )
    return response, {"ev_synth_002"}


def build_abstained_answer(request: QuestionRequest) -> tuple[AnswerResponse, set[str]]:
    """Build a synthetic 'abstained' response with zero retained claims or citations."""
    ver_insufficient = VerificationResult(
        claim_id="clm_synth_unverified",
        state="insufficient",
        evidence_ids_valid=False,
        checked_evidence_ids=[],
        verifier_model_id="deterministic-test-verifier-v1",
        verification_latency_ms=1.0,
        verifier_failed=False,
        rationale="Synthetic test fixture: insufficient retrieved evidence.",
    )
    response = AnswerResponse(
        query_id=request.query_id,
        workspace_id=request.workspace_id,
        privacy_mode=request.privacy_mode,
        answer_outcome="abstained",
        abstained=True,
        abstention_reason="insufficient_evidence",
        abstention_detail=(
            "[TEST FIXTURE] Retrieved evidence was insufficient to verify a supported answer."
        ),
        answer_text="",
        raw_claims_count=1,
        retained_claims=[],
        verifications=[ver_insufficient],
        citations=[],
        model_metadata=SYNTHETIC_MODEL_METADATA,
        latency_ms=SYNTHETIC_LATENCY,
    )
    return response, set()


def build_ready_processing_job(
    workspace_id: str,
    document_id: str,
    document_version: int,
) -> ProcessingJob:
    """Build a synthetic completed ProcessingJob."""
    return ProcessingJob(
        job_id=f"job_synth_{document_id}_v{document_version}",
        document_id=document_id,
        document_version=document_version,
        workspace_id=workspace_id,
        status="ready",
        stage="completed",
        error=None,
        created_at=FIXED_TIMESTAMP,
        started_at=FIXED_TIMESTAMP,
        completed_at=FIXED_TIMESTAMP,
    )


def build_failed_processing_job(
    workspace_id: str,
    document_id: str,
    document_version: int,
) -> ProcessingJob:
    """Build a synthetic failed ProcessingJob with a safe ErrorResponse."""
    return ProcessingJob(
        job_id=f"job_synth_fail_{document_id}_v{document_version}",
        document_id=document_id,
        document_version=document_version,
        workspace_id=workspace_id,
        status="failed",
        stage="failed",
        error=ErrorResponse(
            error_code="SYNTHETIC_PROCESSING_FAILURE",
            message="Synthetic test fixture: simulated PDF extraction failure.",
            retryable=True,
        ),
        created_at=FIXED_TIMESTAMP,
        started_at=FIXED_TIMESTAMP,
        completed_at=FIXED_TIMESTAMP,
    )
