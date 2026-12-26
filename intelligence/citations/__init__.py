"""Citation identifiers, interfaces, and deterministic citation resolver."""

from intelligence.citations.evidence_ids import build_evidence_id, build_evidence_reference
from intelligence.citations.interfaces import CitationResolver, UnimplementedCitationResolver
from intelligence.citations.resolver import DeterministicCitationResolver

__all__ = [
    "CitationResolver",
    "DeterministicCitationResolver",
    "UnimplementedCitationResolver",
    "build_evidence_id",
    "build_evidence_reference",
]
