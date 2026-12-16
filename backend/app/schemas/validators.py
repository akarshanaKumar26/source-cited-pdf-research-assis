"""Reusable runtime contract validators enforcing cross-field and cross-record invariants."""

from backend.app.core.errors import ConflictPlatformError, ValidationPlatformError
from backend.app.schemas.contracts import (
    AnswerResponse,
    DocumentProcessingState,
)

ALLOWED_JOB_TRANSITIONS: dict[DocumentProcessingState, set[DocumentProcessingState]] = {
    "pending": {"processing", "failed"},
    "processing": {"ready", "failed"},
    "ready": set(),
    "failed": set(),
}


def validate_answer_response_invariants(
    answer: AnswerResponse,
    authorized_evidence_ids: set[str],
) -> AnswerResponse:
    """Enforce verified-answer, abstention, and citation integrity invariants."""
    if answer.abstained != (answer.answer_outcome == "abstained"):
        raise ValidationPlatformError(
            "abstained boolean must match answer_outcome == 'abstained'",
            error_code="INVALID_ANSWER_INVARIANT",
        )

    if answer.abstained:
        if answer.abstention_reason is None:
            raise ValidationPlatformError(
                "abstention_reason is required when abstained is true",
                error_code="INVALID_ANSWER_INVARIANT",
            )
        if answer.retained_claims or answer.citations:
            raise ValidationPlatformError(
                "Abstained answer must not contain retained_claims or citations",
                error_code="INVALID_ANSWER_INVARIANT",
            )

    claim_ids = [claim.claim_id for claim in answer.retained_claims]
    if len(claim_ids) != len(set(claim_ids)):
        raise ValidationPlatformError(
            "Duplicate claim_id in retained_claims",
            error_code="DUPLICATE_CLAIM_ID",
        )

    citation_indices = [citation.citation_index for citation in answer.citations]
    if len(citation_indices) != len(set(citation_indices)):
        raise ValidationPlatformError(
            "Duplicate citation_index in citations",
            error_code="DUPLICATE_CITATION_INDEX",
        )

    verifications_by_claim = {v.claim_id: v for v in answer.verifications}
    for claim in answer.retained_claims:
        verification = verifications_by_claim.get(claim.claim_id)
        if (
            verification is None
            or verification.state != "supported"
            or not verification.evidence_ids_valid
        ):
            raise ValidationPlatformError(
                f"Retained claim {claim.claim_id} is not verified as supported with valid evidence IDs",
                error_code="UNVERIFIED_RETAINED_CLAIM",
            )

    for citation in answer.citations:
        ev_id = citation.evidence.evidence_id
        if ev_id not in authorized_evidence_ids:
            raise ValidationPlatformError(
                f"Citation references unauthorized or unknown evidence_id: {ev_id}",
                error_code="UNAUTHORIZED_EVIDENCE_REFERENCE",
            )

    return answer


def validate_processing_job_transition(
    current: DocumentProcessingState,
    target: DocumentProcessingState,
) -> None:
    """Enforce valid ProcessingJob state transitions: pending -> processing -> ready | failed."""
    if target not in ALLOWED_JOB_TRANSITIONS[current]:
        raise ConflictPlatformError(
            f"Invalid processing job state transition: {current} -> {target}",
            error_code="INVALID_JOB_TRANSITION",
        )
