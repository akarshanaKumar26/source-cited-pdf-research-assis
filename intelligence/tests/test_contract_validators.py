"""Comprehensive contract conformance, negative validator, and extraction-only tests."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from intelligence.config.settings import ChunkingConfig
from intelligence.pipeline.contracts import (
    DocumentMetadata,
    ErrorResponse,
    EvidenceReference,
    GeneratedClaim,
    PageExtraction,
    ProcessingJob,
    QuestionProcessingOptions,
    QuestionRequest,
    RetrievedEvidence,
    TextChunk,
    WorkspacePrivacyConfig,
    validate_evidence_set,
    validate_verified_answer,
)
from intelligence.pipeline.errors import ContractValidationError, InvalidEvidenceReferenceError
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.testing import DeterministicTestPDFExtractor, build_synthetic_answer_response
from intelligence.testing.adapters import build_synthetic_ingestion_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"


def _validator(schema_filename: str) -> Draft202012Validator:
    resources = []
    target = None
    for path in SCHEMAS_DIR.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        resources.append((data["$id"], Resource.from_contents(data)))
        if path.name == schema_filename:
            target = data
    assert target is not None
    return Draft202012Validator(target, registry=Registry().with_resources(resources))


def _make_evidence(
    ev_id: str = "ev_1",
    doc_id: str = "doc_1",
    doc_ver: int = 1,
    text: str = "Trusted excerpt.",
) -> EvidenceReference:
    return EvidenceReference(
        evidence_id=ev_id,
        document_id=doc_id,
        document_version=doc_ver,
        chunk_id=f"chk_{doc_id}_v{doc_ver}_p1_0",
        page_number=1,
        original_text=text,
    )


def test_extraction_and_chunking_independent_of_embeddings() -> None:
    """Confirm Phase 2 extract->normalize->chunk runs without an embedding provider."""

    class _IdentityNormalizer:
        def normalize_page(self, page: PageExtraction) -> PageExtraction:
            return page

    class _SingleChunker:
        def chunk_pages(
            self, pages: list[PageExtraction], config: ChunkingConfig
        ) -> list[TextChunk]:
            _, chunks, _ = build_synthetic_ingestion_bundle(
                pages[0].document_id, pages[0].document_version
            )
            return chunks

    orch = IntelligenceOrchestrator(
        extractor=DeterministicTestPDFExtractor(),
        normalizer=_IdentityNormalizer(),
        chunker=_SingleChunker(),
    )
    pages, chunks = orch.extract_and_chunk_document(Path("dummy.pdf"), "doc_synth_001", 1)
    assert len(pages) == 1
    assert len(chunks) == 1


def test_remaining_pydantic_models_conform_to_json_schemas() -> None:
    """Verify DocumentMetadata, RetrievedEvidence, QuestionRequest, ProcessingJob, Privacy, Error."""
    now = datetime(2026, 12, 15, 6, 0, 0, tzinfo=UTC)
    doc = DocumentMetadata(
        document_id="doc_1",
        document_version=1,
        workspace_id="ws_1",
        privacy_mode="local_private",
        filename="paper.pdf",
        mime_type="application/pdf",
        sha256="a" * 64,
        page_count=3,
        processing_state="ready",
        created_at=now,
    )
    _validator("document_metadata.v1.schema.json").validate(doc.to_contract_dict())

    ret = RetrievedEvidence(
        query_id="qry_1",
        retrieval_config_id="dense_v1",
        evidence=_make_evidence(),
        retrieval_method="dense",
        score=0.88,
        score_semantics="cosine_similarity_higher_is_better",
        rank=1,
    )
    _validator("retrieved_evidence.v1.schema.json").validate(ret.to_contract_dict())

    qreq = QuestionRequest(
        query_id="qry_1",
        workspace_id="ws_1",
        privacy_mode="local_private",
        question_text="What is the result?",
        processing_options=QuestionProcessingOptions(top_k=5, retrieval_method="dense"),
    )
    _validator("question_request.v1.schema.json").validate(qreq.to_contract_dict())

    job = ProcessingJob(
        job_id="job_1",
        document_id="doc_1",
        document_version=1,
        workspace_id="ws_1",
        status="processing",
        stage="chunking",
        created_at=now,
        started_at=now,
    )
    _validator("processing_job.v1.schema.json").validate(job.to_contract_dict())

    priv = WorkspacePrivacyConfig(
        workspace_id="ws_cloud",
        privacy_mode="cloud_synced",
        sync_consent_granted=True,
        sync_consent_timestamp=now,
    )
    _validator("workspace_privacy_mode.v1.schema.json").validate(priv.to_contract_dict())

    err = ErrorResponse(error_code="INVALID_REQUEST", message="Bad input", retryable=False)
    _validator("error_response.v1.schema.json").validate(err.to_contract_dict())


def test_negative_negative_char_offset_and_duplicate_evidence() -> None:
    with pytest.raises(ValueError):
        TextChunk(
            chunk_id="c1",
            document_id="d1",
            document_version=1,
            page_number=1,
            chunk_index=0,
            text="abc",
            token_count=1,
            tokenizer_id="tok",
            chunking_config_id="cfg",
            char_start=-1,
            char_end=3,
        )

    hit = RetrievedEvidence(
        query_id="q1",
        retrieval_config_id="cfg1",
        evidence=_make_evidence("ev_dup"),
        retrieval_method="dense",
        score=0.9,
        score_semantics="cosine_similarity_higher_is_better",
        rank=1,
    )
    with pytest.raises(InvalidEvidenceReferenceError, match="Duplicate evidence_id"):
        validate_evidence_set([hit, hit])


def test_negative_authorization_scope_and_version_mismatches() -> None:
    hit = RetrievedEvidence(
        query_id="q1",
        retrieval_config_id="cfg1",
        evidence=_make_evidence("ev_1", doc_id="doc_secret", doc_ver=2),
        retrieval_method="dense",
        score=0.9,
        score_semantics="cosine_similarity_higher_is_better",
        rank=1,
    )
    with pytest.raises(InvalidEvidenceReferenceError, match="unauthorized document_id"):
        validate_evidence_set([hit], authorized_document_ids={"doc_allowed"})

    with pytest.raises(InvalidEvidenceReferenceError, match="document_version=2"):
        validate_evidence_set(
            [hit],
            authorized_document_ids={"doc_secret"},
            expected_document_versions={"doc_secret": 1},
        )


def test_negative_answer_validators_duplicate_claims_tampered_citations_and_outcomes() -> None:
    ans = build_synthetic_answer_response("supported_claim")
    trusted = {"ev_synth_001": ans.citations[0].evidence}
    validate_verified_answer(
        ans,
        authorized_evidence_ids={"ev_synth_001"},
        trusted_evidence_by_id=trusted,
        authorized_document_ids={"doc_synth_001"},
        expected_document_versions={"doc_synth_001": 1},
    )

    # Duplicate claim_id
    dup_claim = ans.model_copy(deep=True)
    dup_claim.retained_claims.append(dup_claim.retained_claims[0])
    with pytest.raises(ContractValidationError, match="Duplicate claim_id"):
        validate_verified_answer(dup_claim, authorized_evidence_ids={"ev_synth_001"})

    # Tampered excerpt (model-generated text mismatching trusted server record)
    tampered = ans.model_copy(deep=True)
    tampered.citations[0].evidence.original_text = "Model hallucinated text."
    with pytest.raises(InvalidEvidenceReferenceError, match="trusted server record"):
        validate_verified_answer(
            tampered,
            authorized_evidence_ids={"ev_synth_001"},
            trusted_evidence_by_id=trusted,
        )

    # Cross-document mismatch / wrong document_version in citation
    wrong_ver = ans.model_copy(deep=True)
    wrong_ver.citations[0].evidence.document_version = 99
    with pytest.raises(InvalidEvidenceReferenceError, match="mismatched document_version"):
        validate_verified_answer(
            wrong_ver,
            authorized_evidence_ids={"ev_synth_001"},
            expected_document_versions={"doc_synth_001": 1},
        )

    # Non-abstained answer with empty retained_claims
    empty_answered = ans.model_copy(deep=True)
    empty_answered.retained_claims = []
    empty_answered.citations = []
    with pytest.raises(ContractValidationError, match="must retain at least one claim"):
        validate_verified_answer(empty_answered, authorized_evidence_ids={"ev_synth_001"})

    # Unsupported & contradicted claims retained
    for bad_state in ("insufficient", "contradicted"):
        bad_ans = ans.model_copy(deep=True)
        bad_ans.verifications[0].state = bad_state
        with pytest.raises(ContractValidationError, match="not verified as supported"):
            validate_verified_answer(bad_ans, authorized_evidence_ids={"ev_synth_001"})

    # Citation referencing non-retained claim
    orphan_cit = ans.model_copy(deep=True)
    orphan_cit.citations[0].claim_id = "clm_filtered_out"
    with pytest.raises(ContractValidationError, match="non-retained claim"):
        validate_verified_answer(orphan_cit, authorized_evidence_ids={"ev_synth_001"})

    # Unknown evidence_id in retained claim
    bad_claim_ev = ans.model_copy(deep=True)
    bad_claim_ev.retained_claims[0] = GeneratedClaim(
        claim_id="clm_synth_1",
        claim_text="Text",
        cited_evidence_ids=["ev_unknown"],
    )
    with pytest.raises(InvalidEvidenceReferenceError, match="unauthorized evidence_id"):
        validate_verified_answer(bad_claim_ev, authorized_evidence_ids={"ev_synth_001"})
