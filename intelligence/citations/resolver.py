"""Deterministic citation resolver mapping claim evidence IDs to trusted metadata."""

from __future__ import annotations

from intelligence.pipeline.contracts import (
    CitationReference,
    EvidenceReference,
    GeneratedClaim,
)
from intelligence.pipeline.errors import InvalidEvidenceReferenceError
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope


class DeterministicCitationResolver:
    """Resolves cited evidence IDs strictly from trusted server-side EvidenceReference records."""

    def resolve_citations(
        self,
        verified_claims: list[GeneratedClaim],
        evidence_by_id: dict[str, EvidenceReference],
        *,
        authorization_scope: RetrievalAuthorizationScope | None = None,
    ) -> list[CitationReference]:
        """Construct CitationReference objects from trusted evidence_by_id only."""
        citations: list[CitationReference] = []
        seen_pairs: set[tuple[str, str]] = set()
        next_index = 1

        allowed_docs = (
            authorization_scope.authorized_document_ids
            if authorization_scope is not None
            else None
        )

        for claim in verified_claims:
            for eid in claim.cited_evidence_ids:
                trusted_evidence = evidence_by_id.get(eid)
                if trusted_evidence is None:
                    raise InvalidEvidenceReferenceError(
                        f"Claim '{claim.claim_id}' cited unknown evidence_id '{eid}'."
                    )

                if (
                    authorization_scope is not None
                    and allowed_docs is not None
                    and not authorization_scope.is_chunk_authorized(
                        workspace_id=authorization_scope.workspace_id,
                        document_id=trusted_evidence.document_id,
                        document_version=trusted_evidence.document_version,
                        allowed_doc_ids=allowed_docs,
                    )
                ):
                        raise InvalidEvidenceReferenceError(
                            f"Claim '{claim.claim_id}' cited unauthorized evidence "
                            f"'{eid}' (doc={trusted_evidence.document_id} "
                            f"v={trusted_evidence.document_version})."
                        )

                pair = (claim.claim_id, eid)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                citations.append(
                    CitationReference(
                        citation_index=next_index,
                        claim_id=claim.claim_id,
                        evidence=trusted_evidence,
                    )
                )
                next_index += 1

        return citations
