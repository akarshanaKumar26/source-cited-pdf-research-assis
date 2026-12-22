"""Deterministic evidence identifier construction preserving version & page provenance."""

import hashlib

from intelligence.pipeline.contracts import EvidenceReference, TextChunk


def build_evidence_id(query_id: str, chunk: TextChunk) -> str:
    """Derive a stable, deterministic evidence_id from query, version, page, and chunk."""
    material = (
        f"{query_id}|{chunk.document_id}|v{chunk.document_version}"
        f"|p{chunk.page_number}|{chunk.chunk_id}"
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
    return f"ev_{digest}"


def build_evidence_reference(query_id: str, chunk: TextChunk) -> EvidenceReference:
    """Construct a contract-conforming EvidenceReference from a trusted TextChunk."""
    return EvidenceReference(
        evidence_id=build_evidence_id(query_id, chunk),
        document_id=chunk.document_id,
        document_version=chunk.document_version,
        chunk_id=chunk.chunk_id,
        page_number=chunk.page_number,
        original_text=chunk.text,
    )
