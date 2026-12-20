"""Phase 1 unit tests for intelligence package, contracts, adapters, and research config."""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from intelligence.config.settings import ChunkingConfig, IntelligenceConfig
from intelligence.pipeline.contracts import (
    ExperimentMetadata,
    ExperimentRetrievalConfig,
    GeneratedClaim,
    LatencyBreakdownMs,
    QuestionRequest,
    TextChunk,
    VerificationResult,
    validate_chunk_sequence,
    validate_verified_answer,
)
from intelligence.pipeline.errors import (
    ContractValidationError,
    InvalidEvidenceReferenceError,
    NotImplementedCapabilityError,
    ProviderUnavailableError,
)
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.testing import (
    DeterministicTestLLMProvider,
    DeterministicTestPDFExtractor,
    DeterministicTestQAPipeline,
    build_synthetic_answer_response,
    build_synthetic_ingestion_bundle,
)
from research.experiments.config import DatasetManifest, ResearchExperimentConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"


def _schema_validator(schema_filename: str) -> Draft202012Validator:
    resources = []
    target_schema = None
    for path in SCHEMAS_DIR.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        resources.append((data["$id"], Resource.from_contents(data)))
        if path.name == schema_filename:
            target_schema = data
    assert target_schema is not None
    return Draft202012Validator(target_schema, registry=Registry().with_resources(resources))


def test_config_validation_bounds() -> None:
    cfg = IntelligenceConfig()
    assert 150 <= cfg.chunking.target_tokens <= 200
    assert 20 <= cfg.chunking.overlap_tokens <= 30

    with pytest.raises(ValueError, match="max_model_tokens"):
        ChunkingConfig(target_tokens=300, max_model_tokens=256)

    with pytest.raises(ValueError, match="overlap_tokens"):
        ChunkingConfig(target_tokens=100, overlap_tokens=100, max_model_tokens=256)


def test_unimplemented_orchestrator_fails_explicitly() -> None:
    orch = IntelligenceOrchestrator()
    with pytest.raises(NotImplementedCapabilityError):
        orch.ingest_document(Path("dummy.pdf"), "doc_1", 1)

    req = QuestionRequest(
        query_id="q1",
        workspace_id="ws1",
        privacy_mode="local_private",
        question_text="What is this?",
    )
    with pytest.raises(NotImplementedCapabilityError):
        orch.answer_question(req)


def test_runtime_invariants_and_research_raw_claims() -> None:
    with pytest.raises(ValueError, match="char_end"):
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
            char_start=10,
            char_end=5,
        )

    chunk = TextChunk(
        chunk_id="c1",
        document_id="d1",
        document_version=1,
        page_number=1,
        chunk_index=0,
        text="abc",
        token_count=1,
        tokenizer_id="tok",
        chunking_config_id="cfg",
        char_start=0,
        char_end=3,
    )
    with pytest.raises(ContractValidationError, match="Duplicate chunk_id"):
        validate_chunk_sequence([chunk, chunk])

    with pytest.raises(ValueError, match="insufficient"):
        VerificationResult(
            claim_id="clm1",
            state="supported",
            evidence_ids_valid=False,
            checked_evidence_ids=[],
            verifier_model_id="qwen3:4b",
            verification_latency_ms=10.0,
            verifier_failed=True,
        )

    # Research ExperimentMetadata preserves invalid/empty citations for Group A/B measurement
    raw_claim_invalid = GeneratedClaim(
        claim_id="clm_raw_1",
        claim_text="Unsupported experimental claim.",
        cited_evidence_ids=[],
    )
    exp = ExperimentMetadata(
        experiment_id="exp_a_001",
        experiment_group="A",
        dataset_version="synthetic_v1",
        generator_model_id="qwen3:4b",
        embedding_model_id="sentence-transformers/all-MiniLM-L6-v2",
        prompt_version="qa_v1",
        retrieval_config=ExperimentRetrievalConfig(
            method="dense", top_k=5, chunk_size=180, chunk_overlap=25
        ),
        timing_ms=LatencyBreakdownMs(
            retrieval_ms=1.0, generation_ms=2.0, verification_ms=0.0, total_ms=3.0
        ),
        raw_claims=[raw_claim_invalid],
    )
    _schema_validator("experiment_metadata.v1.schema.json").validate(exp.to_contract_dict())


def test_deterministic_test_adapters_and_all_scenarios() -> None:
    pages, chunks, embeddings = build_synthetic_ingestion_bundle()
    assert len(pages) == 1 and len(chunks) == 1 and len(embeddings) == 1
    _schema_validator("page_extraction.v1.schema.json").validate(pages[0].to_contract_dict())
    _schema_validator("text_chunk.v1.schema.json").validate(chunks[0].to_contract_dict())

    extractor = DeterministicTestPDFExtractor()
    assert len(extractor.extract_pages(Path("x.pdf"), "doc_synth_001", 1)) == 1

    llm_ok = DeterministicTestLLMProvider(fail=False)
    assert "claims" in llm_ok.generate_structured("sys", "usr", IntelligenceConfig().model_provider)

    llm_fail = DeterministicTestLLMProvider(fail=True)
    with pytest.raises(ProviderUnavailableError):
        llm_fail.generate_structured("sys", "usr", IntelligenceConfig().model_provider)

    req = QuestionRequest(
        query_id="qry_1",
        workspace_id="ws_1",
        privacy_mode="local_private",
        question_text="Where do embeddings run?",
    )
    answer_validator = _schema_validator("answer_response.v1.schema.json")
    for scenario in (
        "supported_claim",
        "insufficient_evidence",
        "contradicted_claim",
        "partial_answer",
        "full_abstention",
    ):
        resp = DeterministicTestQAPipeline(scenario=scenario).answer_question(req)
        answer_validator.validate(resp.to_contract_dict())
        validate_verified_answer(resp, authorized_evidence_ids={"ev_synth_001"})

    with pytest.raises(InvalidEvidenceReferenceError):
        build_synthetic_answer_response("invalid_evidence_reference", request=req)

    with pytest.raises(ProviderUnavailableError):
        build_synthetic_answer_response("provider_failure", request=req)


def test_research_config_and_manifest_validation() -> None:
    exp_cfg = ResearchExperimentConfig(
        experiment_id="exp_c_001",
        experiment_group="C",
        dataset_version="example_synthetic_v1",
        enable_verification=True,
        allow_abstention=True,
    )
    assert exp_cfg.experiment_group == "C"
    assert len(exp_cfg.evaluation.metrics) == 12

    manifest_path = REPO_ROOT / "research" / "datasets" / "manifest.example.json"
    manifest = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    assert manifest.dataset_version == "example_synthetic_v1"
