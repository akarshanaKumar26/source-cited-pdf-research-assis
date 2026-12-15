"""Typed interface for selective answering and controlled abstention."""

from typing import Protocol, runtime_checkable

from intelligence.pipeline.contracts import (
    AbstentionReason,
    AnswerOutcome,
    GeneratedClaim,
    VerificationResult,
)
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class SelectiveAnswerer(Protocol):
    """Filters unsupported claims and decides answered / partially_answered / abstained."""

    def select_answer(
        self,
        claims: list[GeneratedClaim],
        verifications: list[VerificationResult],
    ) -> tuple[AnswerOutcome, bool, AbstentionReason | None, list[GeneratedClaim]]:
        """Return (answer_outcome, abstained, abstention_reason, retained_claims)."""
        ...


class UnimplementedSelectiveAnswerer:
    """Phase 1 placeholder that fails explicitly until Phase 5 implementation."""

    def select_answer(
        self,
        claims: list[GeneratedClaim],
        verifications: list[VerificationResult],
    ) -> tuple[AnswerOutcome, bool, AbstentionReason | None, list[GeneratedClaim]]:
        raise NotImplementedCapabilityError("selective_answering")
