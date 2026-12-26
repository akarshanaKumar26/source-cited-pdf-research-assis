"""Selective answering, controlled abstention, and deterministic verified answer assembly."""

from __future__ import annotations

from intelligence.pipeline.contracts import (
    AbstentionReason,
    AnswerOutcome,
    CitationReference,
    GeneratedClaim,
    VerificationResult,
)


class ConservativeSelectiveAnswerer:
    """Retains only verified supported claims and abstains when no claims are supported."""

    def select_answer(
        self,
        claims: list[GeneratedClaim],
        verifications: list[VerificationResult],
    ) -> tuple[AnswerOutcome, bool, AbstentionReason | None, list[GeneratedClaim]]:
        """Return (answer_outcome, abstained, abstention_reason, retained_claims)."""
        if not claims:
            return "abstained", True, "insufficient_evidence", []

        by_claim_id = {v.claim_id: v for v in verifications}
        retained: list[GeneratedClaim] = []
        any_verifier_failed = False
        any_contradicted = False
        any_invalid_citations = False

        for claim in claims:
            v = by_claim_id.get(claim.claim_id)
            if v is None:
                continue
            if v.verifier_failed:
                any_verifier_failed = True
                continue
            if not v.evidence_ids_valid:
                any_invalid_citations = True
                continue
            if v.state == "contradicted":
                any_contradicted = True
                continue
            if v.state == "supported":
                retained.append(claim)

        if not retained:
            if any_verifier_failed:
                return "abstained", True, "verifier_unavailable", []
            if any_contradicted:
                return "abstained", True, "contradictory_evidence", []
            if any_invalid_citations:
                return "abstained", True, "invalid_citations_detected", []
            return "abstained", True, "all_claims_unsupported", []

        if len(retained) == len(claims):
            return "answered", False, None, retained
        return "partially_answered", False, None, retained


def assemble_verified_answer_text(
    *,
    outcome: AnswerOutcome,
    abstention_reason: AbstentionReason | None,
    retained_claims: list[GeneratedClaim],
    citations: list[CitationReference],
) -> str:
    """Reconstruct user-facing answer text deterministically from verified claims only."""
    if outcome == "abstained" or not retained_claims:
        reason_messages = {
            "no_relevant_evidence": "I cannot answer because no relevant authorized evidence was retrieved.",
            "insufficient_evidence": "I cannot answer because the retrieved evidence is insufficient to support a verified claim.",
            "all_claims_unsupported": "I cannot provide a verified answer because none of the candidate claims could be verified against the retrieved evidence.",
            "contradictory_evidence": "I cannot provide a definitive answer because the retrieved evidence contains unresolved contradictions.",
            "invalid_citations_detected": "I cannot provide a verified answer because candidate citations could not be validated against authorized evidence.",
            "verifier_unavailable": "I cannot provide a verified answer because the evidence verification service is currently unavailable.",
        }
        return reason_messages.get(
            abstention_reason or "insufficient_evidence",
            "I cannot provide a verified answer from the available evidence.",
        )

    cits_by_claim: dict[str, list[int]] = {}
    for cit in citations:
        cits_by_claim.setdefault(cit.claim_id, []).append(cit.citation_index)

    parts: list[str] = []
    for claim in retained_claims:
        text = claim.claim_text.strip()
        if not text.endswith((".", "!", "?")):
            text += "."
        indices = cits_by_claim.get(claim.claim_id, [])
        if indices:
            markers = "".join(f"[{idx}]" for idx in indices)
            parts.append(f"{text} {markers}")
        else:
            parts.append(text)

    body = " ".join(parts)
    if outcome == "partially_answered":
        return (
            f"{body} (Note: Some parts of the question could not be verified from the available evidence and were omitted.)"
        )
    return body
