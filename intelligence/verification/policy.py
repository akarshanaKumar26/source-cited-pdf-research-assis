"""Configurable conservative verification decision policy."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from intelligence.pipeline.contracts import VerificationState
from intelligence.verification.consistency import ConsistencyCheckResult
from intelligence.verification.nli_provider import NLIScore


class VerificationPolicyConfig(BaseModel):
    """Frozen conservative policy parameters for claim verification."""

    model_config = ConfigDict(frozen=True)

    entailment_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    contradiction_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    entailment_margin: float = Field(default=0.15, ge=0.0, le=1.0)
    require_consistency_checks: bool = True


def classify_nli_and_consistency(
    *,
    nli_score: NLIScore,
    consistency: ConsistencyCheckResult,
    policy: VerificationPolicyConfig,
) -> tuple[VerificationState, str]:
    """Map NLI probabilities + deterministic consistency checks to canonical VerificationState."""
    if nli_score.oversized_hypothesis:
        return "insufficient", "hypothesis_exceeds_model_limit"

    if policy.require_consistency_checks and not consistency.passed:
        if consistency.contradiction_detected:
            return "contradicted", f"consistency_contradiction:{','.join(consistency.reasons)}"
        return "insufficient", f"consistency_failed:{','.join(consistency.reasons)}"

    if nli_score.contradiction_prob >= policy.contradiction_threshold and (
        nli_score.contradiction_prob >= nli_score.entailment_prob
    ):
        return (
            "contradicted",
            f"nli_contradiction(c={nli_score.contradiction_prob:.3f},e={nli_score.entailment_prob:.3f})",
        )

    if (
        nli_score.entailment_prob >= policy.entailment_threshold
        and (nli_score.entailment_prob - nli_score.contradiction_prob) >= policy.entailment_margin
        and nli_score.entailment_prob > nli_score.neutral_prob
    ):
        return (
            "supported",
            f"nli_entailed(e={nli_score.entailment_prob:.3f},c={nli_score.contradiction_prob:.3f})",
        )

    return (
        "insufficient",
        f"nli_insufficient(e={nli_score.entailment_prob:.3f},c={nli_score.contradiction_prob:.3f},n={nli_score.neutral_prob:.3f})",
    )
