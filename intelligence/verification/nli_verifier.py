"""Claim-level semantic evidence verifier implementing ClaimVerifier."""

from __future__ import annotations

import re
import time
from typing import Protocol, runtime_checkable

from intelligence.config.settings import EmbeddingConfig, ModelProviderConfig
from intelligence.embeddings.interfaces import EmbeddingProvider
from intelligence.pipeline.contracts import (
    EvidenceReference,
    GeneratedClaim,
    VerificationResult,
)
from intelligence.pipeline.errors import (
    ContractValidationError,
    InvalidEvidenceReferenceError,
    ProviderUnavailableError,
)
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.verification.consistency import (
    build_nli_unit_equivalence_note,
    check_claim_consistency,
)
from intelligence.verification.evidence_selector import select_evidence_window
from intelligence.verification.nli_provider import DebertaNLIProvider, NLIScore
from intelligence.verification.nli_provisioning import PINNED_NLI_MODEL_ID
from intelligence.verification.policy import VerificationPolicyConfig, classify_nli_and_consistency
from intelligence.verification.relevance import assess_claim_relevance

_EXPLICIT_ATTR_RE = re.compile(
    r"\b(Report\s+[A-Z0-9]+|Table\s+\d+|Figure\s+\d+|according\s+to\b)",
    flags=re.IGNORECASE,
)


@runtime_checkable
class NLIProviderProtocol(Protocol):
    def score_batch(
        self, pairs: list[tuple[str, str]], *, batch_size: int = 16
    ) -> list[NLIScore]: ...


class NLIEvidenceVerifier:
    """Verifies atomic claims against trusted evidence using NLI + deterministic consistency."""

    def __init__(
        self,
        *,
        nli_provider: NLIProviderProtocol | None = None,
        policy: VerificationPolicyConfig | None = None,
        verifier_model_id: str = PINNED_NLI_MODEL_ID,
        relevance_embedder: EmbeddingProvider | None = None,
        relevance_embedding_config: EmbeddingConfig | None = None,
    ) -> None:
        self._nli = nli_provider or DebertaNLIProvider(model_id=verifier_model_id)
        self._policy = policy or VerificationPolicyConfig()
        self._verifier_model_id = verifier_model_id
        self._relevance_embedder = relevance_embedder
        self._relevance_embedding_config = relevance_embedding_config

    def verify_claims(
        self,
        claims: list[GeneratedClaim],
        evidence_by_id: dict[str, EvidenceReference],
        config: ModelProviderConfig,
    ) -> list[VerificationResult]:
        """ClaimVerifier protocol method."""
        return self.verify_claims_with_scope(
            claims=claims,
            evidence_by_id=evidence_by_id,
            config=config,
            authorization_scope=None,
            require_scope=False,
        )

    def verify_claims_with_scope(
        self,
        claims: list[GeneratedClaim],
        evidence_by_id: dict[str, EvidenceReference],
        config: ModelProviderConfig,
        *,
        authorization_scope: RetrievalAuthorizationScope | None,
        all_authorized_evidence: list[EvidenceReference] | None = None,
        question_text: str | None = None,
        require_scope: bool = True,
    ) -> list[VerificationResult]:
        """Verify claims conservatively with optional scope enforcement and cross-doc conflict checks."""
        if require_scope and authorization_scope is None:
            raise InvalidEvidenceReferenceError(
                "Missing retrieval authorization scope for claim verification."
            )

        results: list[VerificationResult] = []
        allowed_docs = (
            authorization_scope.authorized_document_ids
            if authorization_scope is not None
            else None
        )

        for claim in claims:
            t0 = time.perf_counter()
            if not claim.cited_evidence_ids:
                results.append(
                    VerificationResult(
                        claim_id=claim.claim_id,
                        state="insufficient",
                        evidence_ids_valid=False,
                        checked_evidence_ids=[],
                        verifier_model_id=self._verifier_model_id,
                        verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        verifier_failed=False,
                        rationale="no_cited_evidence_ids",
                    )
                )
                continue

            resolved_evs: list[EvidenceReference] = []
            invalid_id = False
            for eid in claim.cited_evidence_ids:
                ev = evidence_by_id.get(eid)
                if ev is None:
                    invalid_id = True
                    break
                if (
                    authorization_scope is not None
                    and allowed_docs is not None
                    and not authorization_scope.is_chunk_authorized(
                        workspace_id=authorization_scope.workspace_id,
                        document_id=ev.document_id,
                        document_version=ev.document_version,
                        allowed_doc_ids=allowed_docs,
                    )
                ):
                        invalid_id = True
                        break
                resolved_evs.append(ev)

            if invalid_id or not resolved_evs:
                results.append(
                    VerificationResult(
                        claim_id=claim.claim_id,
                        state="insufficient",
                        evidence_ids_valid=False,
                        checked_evidence_ids=list(claim.cited_evidence_ids),
                        verifier_model_id=self._verifier_model_id,
                        verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        verifier_failed=False,
                        rationale="unknown_or_unauthorized_evidence_id",
                    )
                )
                continue

            ev_texts = [ev.original_text for ev in resolved_evs]
            consistency = check_claim_consistency(claim.claim_text, ev_texts)

            try:
                # Score each cited evidence passage window + combined window when multi-evidence.
                pairs: list[tuple[str, str]] = []
                selected_windows: list[str] = []
                for ev in resolved_evs:
                    win = select_evidence_window(ev.original_text, claim.claim_text)
                    selected_windows.append(win)
                    note = build_nli_unit_equivalence_note(claim.claim_text, ev.original_text)
                    pairs.append((win + note, claim.claim_text))
                if len(resolved_evs) > 1:
                    combined_full = "\n".join(ev_texts)
                    combined_win = "\n".join(selected_windows)[:1200]
                    note = build_nli_unit_equivalence_note(claim.claim_text, combined_full)
                    pairs.append((combined_win + note, claim.claim_text))
                nli_scores = self._nli.score_batch(pairs, batch_size=16)
            except (ProviderUnavailableError, ContractValidationError, RuntimeError) as exc:
                results.append(
                    VerificationResult(
                        claim_id=claim.claim_id,
                        state="insufficient",
                        evidence_ids_valid=True,
                        checked_evidence_ids=list(claim.cited_evidence_ids),
                        verifier_model_id=self._verifier_model_id,
                        verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        verifier_failed=True,
                        failure_reason=str(exc),
                        rationale="verifier_provider_failure",
                    )
                )
                continue

            # Conservative aggregation over cited evidence scores:
            # if any cited evidence contradicts, treat as contradicted; otherwise take best entailment.
            chosen_score = max(
                nli_scores,
                key=lambda s: (
                    1 if s.contradiction_prob >= self._policy.contradiction_threshold else 0,
                    s.entailment_prob - s.contradiction_prob,
                ),
            )
            state, rationale = classify_nli_and_consistency(
                nli_score=chosen_score,
                consistency=consistency,
                policy=self._policy,
            )

            if state == "supported" and question_text is not None:
                rel = assess_claim_relevance(
                    claim.claim_text,
                    question_text,
                    cited_evidence_texts=ev_texts,
                    embedder=self._relevance_embedder,
                    embedding_config=self._relevance_embedding_config,
                )
                if not rel.relevant:
                    state = "insufficient"
                    rationale = rel.reason

            # Check other authorized evidence for contradictions only when the claim is an
            # unattributed assertion about an objective fact. Explicitly source-attributed claims
            # (e.g. "Report A states X") remain supported even if Report B states Y.
            is_attributed = bool(_EXPLICIT_ATTR_RE.search(claim.claim_text))
            if (
                state == "supported"
                and not is_attributed
                and all_authorized_evidence
                and "conflict" not in claim.claim_text.casefold()
                and "contradict" not in claim.claim_text.casefold()
            ):
                cited_set = {ev.evidence_id for ev in resolved_evs}
                other_evs = [
                    ev
                    for ev in all_authorized_evidence
                    if ev.evidence_id not in cited_set
                    and (
                        authorization_scope is None
                        or allowed_docs is None
                        or authorization_scope.is_chunk_authorized(
                            workspace_id=authorization_scope.workspace_id,
                            document_id=ev.document_id,
                            document_version=ev.document_version,
                            allowed_doc_ids=allowed_docs,
                        )
                    )
                ]
                if other_evs:
                    try:
                        other_scores = self._nli.score_batch(
                            [(ev.original_text, claim.claim_text) for ev in other_evs],
                            batch_size=16,
                        )
                        for other_ev, o_score in zip(other_evs, other_scores, strict=True):
                            if (
                                o_score.contradiction_prob >= self._policy.contradiction_threshold
                                and o_score.contradiction_prob > o_score.entailment_prob
                            ):
                                state = "contradicted"
                                rationale = (
                                    f"contradicted_by_other_authorized_evidence:{other_ev.evidence_id}"
                                )
                                break
                    except ProviderUnavailableError:
                        pass

            results.append(
                VerificationResult(
                    claim_id=claim.claim_id,
                    state=state,
                    evidence_ids_valid=True,
                    checked_evidence_ids=list(claim.cited_evidence_ids),
                    verifier_model_id=self._verifier_model_id,
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    verifier_failed=False,
                    rationale=rationale,
                )
            )

        return results
