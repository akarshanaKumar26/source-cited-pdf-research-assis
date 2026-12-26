"""Internal verification failure taxonomy distinguishing generation, citation, and evidence failures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from intelligence.pipeline.contracts import (
    AnswerOutcome,
    RetrievedEvidence,
    VerificationResult,
)

FailureCategory = Literal[
    "supported_full_answer",
    "supported_partial_answer",
    "no_authorized_evidence",
    "insufficient_retrieved_evidence",
    "unsupported_generated_claim",
    "contradictory_evidence",
    "irrelevant_generated_claim",
    "invalid_citation_reference",
    "malformed_generated_output",
    "provider_failure",
]


@dataclass(frozen=True, slots=True)
class VerificationDiagnostics:
    """Internal diagnostic breakdown without modifying canonical AnswerResponse contracts."""

    primary_category: FailureCategory
    categories_present: tuple[FailureCategory, ...]
    rejected_claim_count: int
    supported_claim_count: int


def classify_failure_diagnostics(
    *,
    retrieved_evidence: list[RetrievedEvidence],
    verifications: list[VerificationResult],
    outcome: AnswerOutcome,
    draft_malformed: bool = False,
    provider_failed: bool = False,
) -> VerificationDiagnostics:
    """Classify the internal verification outcome into the explicit failure taxonomy."""
    if provider_failed or any(v.verifier_failed for v in verifications):
        return VerificationDiagnostics(
            primary_category="provider_failure",
            categories_present=("provider_failure",),
            rejected_claim_count=len(verifications),
            supported_claim_count=0,
        )
    if not retrieved_evidence:
        return VerificationDiagnostics(
            primary_category="no_authorized_evidence",
            categories_present=("no_authorized_evidence",),
            rejected_claim_count=0,
            supported_claim_count=0,
        )
    if draft_malformed:
        return VerificationDiagnostics(
            primary_category="malformed_generated_output",
            categories_present=("malformed_generated_output",),
            rejected_claim_count=0,
            supported_claim_count=0,
        )

    present: list[FailureCategory] = []
    supported = sum(1 for v in verifications if v.state == "supported" and v.evidence_ids_valid)
    rejected = len(verifications) - supported

    for v in verifications:
        if v.state == "supported" and v.evidence_ids_valid:
            continue
        rat = (v.rationale or "").lower()
        if not v.evidence_ids_valid:
            cat: FailureCategory = "invalid_citation_reference"
        elif "relevant" in rat or "injection" in rat:
            cat = "irrelevant_generated_claim"
        elif v.state == "contradicted":
            cat = "contradictory_evidence"
        else:
            cat = "unsupported_generated_claim"
        if cat not in present:
            present.append(cat)

    if outcome == "answered":
        primary: FailureCategory = "supported_full_answer"
    elif outcome == "partially_answered":
        primary = "supported_partial_answer"
    elif present:
        primary = present[0]
    else:
        primary = "insufficient_retrieved_evidence"
        present.append(primary)

    return VerificationDiagnostics(
        primary_category=primary,
        categories_present=tuple(present) or (primary,),
        rejected_claim_count=rejected,
        supported_claim_count=supported,
    )
