"""Typed interface for deterministic citation resolution."""

from typing import Protocol, runtime_checkable

from intelligence.pipeline.contracts import (
    CitationReference,
    EvidenceReference,
    GeneratedClaim,
)
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class CitationResolver(Protocol):
    """Resolves verified claim evidence IDs against trusted server records."""

    def resolve_citations(
        self,
        verified_claims: list[GeneratedClaim],
        evidence_by_id: dict[str, EvidenceReference],
    ) -> list[CitationReference]:
        """Construct CitationReference objects from trusted evidence only."""
        ...


class UnimplementedCitationResolver:
    """Phase 1 placeholder that fails explicitly until Phase 4/5 implementation."""

    def resolve_citations(
        self,
        verified_claims: list[GeneratedClaim],
        evidence_by_id: dict[str, EvidenceReference],
    ) -> list[CitationReference]:
        raise NotImplementedCapabilityError("citation_resolution")
