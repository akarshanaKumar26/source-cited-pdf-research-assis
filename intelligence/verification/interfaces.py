"""Typed interface for claim-level semantic verification."""

from typing import Protocol, runtime_checkable

from intelligence.config.settings import ModelProviderConfig
from intelligence.pipeline.contracts import (
    EvidenceReference,
    GeneratedClaim,
    VerificationResult,
)
from intelligence.pipeline.errors import NotImplementedCapabilityError


@runtime_checkable
class ClaimVerifier(Protocol):
    """Performs separate semantic verification of each generated claim."""

    def verify_claims(
        self,
        claims: list[GeneratedClaim],
        evidence_by_id: dict[str, EvidenceReference],
        config: ModelProviderConfig,
    ) -> list[VerificationResult]:
        """Verify claims conservatively; failures must mark state='insufficient'."""
        ...


class UnimplementedClaimVerifier:
    """Phase 1 placeholder that fails explicitly until Phase 5 implementation."""

    def verify_claims(
        self,
        claims: list[GeneratedClaim],
        evidence_by_id: dict[str, EvidenceReference],
        config: ModelProviderConfig,
    ) -> list[VerificationResult]:
        raise NotImplementedCapabilityError("claim_verification")
