"""Typed interface for evidence-grounded structured claim generation."""

from typing import Protocol, runtime_checkable

from intelligence.config.settings import ModelProviderConfig
from intelligence.pipeline.contracts import GeneratedClaim, RetrievedEvidence
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class AnswerGenerator(Protocol):
    """Generates structured claims referencing retrieved evidence IDs."""

    def generate_claims(
        self,
        question_text: str,
        evidence: list[RetrievedEvidence],
        config: ModelProviderConfig,
    ) -> tuple[str, list[GeneratedClaim]]:
        """Return (raw_answer_text, list_of_generated_claims)."""
        ...


class UnimplementedAnswerGenerator:
    """Phase 1 placeholder that fails explicitly until Phase 4 implementation."""

    def generate_claims(
        self,
        question_text: str,
        evidence: list[RetrievedEvidence],
        config: ModelProviderConfig,
    ) -> tuple[str, list[GeneratedClaim]]:
        raise NotImplementedCapabilityError("answer_generation")
