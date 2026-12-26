"""Claim extraction, NLI verification, consistency checks, and decision policies."""

from intelligence.verification.claim_extractor import AtomicClaimExtractor
from intelligence.verification.consistency import ConsistencyCheckResult, check_claim_consistency
from intelligence.verification.interfaces import ClaimVerifier, UnimplementedClaimVerifier
from intelligence.verification.nli_provider import DebertaNLIProvider, NLIScore
from intelligence.verification.nli_provisioning import (
    PINNED_NLI_MODEL_ID,
    PINNED_NLI_REVISION,
    provision_nli_model,
    resolve_local_nli_snapshot,
    verify_nli_artifacts,
)
from intelligence.verification.nli_verifier import NLIEvidenceVerifier
from intelligence.verification.policy import VerificationPolicyConfig, classify_nli_and_consistency

__all__ = [
    "PINNED_NLI_MODEL_ID",
    "PINNED_NLI_REVISION",
    "AtomicClaimExtractor",
    "ClaimVerifier",
    "ConsistencyCheckResult",
    "DebertaNLIProvider",
    "NLIEvidenceVerifier",
    "NLIScore",
    "UnimplementedClaimVerifier",
    "VerificationPolicyConfig",
    "check_claim_consistency",
    "classify_nli_and_consistency",
    "provision_nli_model",
    "resolve_local_nli_snapshot",
    "verify_nli_artifacts",
]
