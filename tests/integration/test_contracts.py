"""Contract schema, cross-reference, and runtime invariant validation tests."""

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry, Resource

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "contracts" / "schemas"
EXAMPLES_DIR = REPO_ROOT / "contracts" / "examples"


def _load_registry() -> tuple[dict[str, dict], Registry]:
    schemas: dict[str, dict] = {}
    resources: list[tuple[str, Resource]] = []
    for path in sorted(SCHEMAS_DIR.glob("*.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        schemas[path.name] = schema
        resources.append((schema["$id"], Resource.from_contents(schema)))
    return schemas, Registry().with_resources(resources)


SCHEMAS, REGISTRY = _load_registry()


def _validate_schema(schema_name: str, instance: dict) -> None:
    validator = Draft202012Validator(SCHEMAS[schema_name], registry=REGISTRY)
    validator.validate(instance)


def _validate_chunk_runtime(chunk: dict) -> None:
    if chunk["char_end"] < chunk["char_start"]:
        raise ValueError("char_end must be greater than or equal to char_start")


def _validate_answer_runtime(
    answer: dict,
    authorized_evidence_ids: set[str],
) -> None:
    """Enforce cross-field and verified-output invariants beyond JSON Schema."""
    if answer["abstained"] != (answer["answer_outcome"] == "abstained"):
        raise ValueError("abstained boolean must match answer_outcome == 'abstained'")
    if answer["abstained"]:
        if not answer.get("abstention_reason"):
            raise ValueError("abstention_reason is required when abstained is true")
        if answer["retained_claims"] or answer["citations"]:
            raise ValueError("abstained answer must not contain retained_claims or citations")

    claim_ids = [c["claim_id"] for c in answer["retained_claims"]]
    if len(claim_ids) != len(set(claim_ids)):
        raise ValueError("Duplicate claim_id in retained_claims")

    citation_indices = [c["citation_index"] for c in answer["citations"]]
    if len(citation_indices) != len(set(citation_indices)):
        raise ValueError("Duplicate citation_index in citations")

    verifications_by_claim = {v["claim_id"]: v for v in answer["verifications"]}
    for claim in answer["retained_claims"]:
        ver = verifications_by_claim.get(claim["claim_id"])
        if ver is None or ver["state"] != "supported" or not ver["evidence_ids_valid"]:
            raise ValueError(
                f"Retained claim {claim['claim_id']} is not verified as supported with valid evidence IDs"
            )

    for citation in answer["citations"]:
        ev_id = citation["evidence"]["evidence_id"]
        if ev_id not in authorized_evidence_ids:
            raise ValueError(f"Citation references unauthorized or unknown evidence_id: {ev_id}")


def test_all_schemas_valid_draft_2020_12() -> None:
    """Validate every schema against the JSON Schema Draft 2020-12 meta-schema."""
    assert len(SCHEMAS) == 14
    for name, schema in SCHEMAS.items():
        Draft202012Validator.check_schema(schema)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema", name


def test_positive_synthetic_examples_conform() -> None:
    """Validate all synthetic examples against their schemas and runtime invariants."""
    qa = json.loads((EXAMPLES_DIR / "qa_pipeline_example.v1.json").read_text(encoding="utf-8"))
    _validate_schema("answer_response.v1.schema.json", qa)
    _validate_answer_runtime(qa, authorized_evidence_ids={"ev_001"})

    bundle = json.loads(
        (EXAMPLES_DIR / "ingestion_and_privacy_example.v1.json").read_text(encoding="utf-8")
    )
    mapping = {
        "document_metadata": "document_metadata.v1.schema.json",
        "page_extraction": "page_extraction.v1.schema.json",
        "text_chunk": "text_chunk.v1.schema.json",
        "retrieved_evidence": "retrieved_evidence.v1.schema.json",
        "question_request": "question_request.v1.schema.json",
        "processing_job": "processing_job.v1.schema.json",
        "workspace_privacy_mode": "workspace_privacy_mode.v1.schema.json",
        "error_response": "error_response.v1.schema.json",
        "experiment_metadata": "experiment_metadata.v1.schema.json",
    }
    for key, schema_name in mapping.items():
        _validate_schema(schema_name, bundle[key])
    _validate_chunk_runtime(bundle["text_chunk"])


def test_negative_invalid_page_number() -> None:
    """Reject physical PDF page_number < 1."""
    bundle = json.loads(
        (EXAMPLES_DIR / "ingestion_and_privacy_example.v1.json").read_text(encoding="utf-8")
    )
    bad_page = copy.deepcopy(bundle["page_extraction"])
    bad_page["page_number"] = 0
    with pytest.raises(ValidationError):
        _validate_schema("page_extraction.v1.schema.json", bad_page)


def test_negative_invalid_character_offsets() -> None:
    """Reject negative char_start via schema and char_end < char_start via runtime check."""
    bundle = json.loads(
        (EXAMPLES_DIR / "ingestion_and_privacy_example.v1.json").read_text(encoding="utf-8")
    )
    bad_neg = copy.deepcopy(bundle["text_chunk"])
    bad_neg["char_start"] = -1
    with pytest.raises(ValidationError):
        _validate_schema("text_chunk.v1.schema.json", bad_neg)

    bad_order = copy.deepcopy(bundle["text_chunk"])
    bad_order["char_start"] = 25
    bad_order["char_end"] = 10
    _validate_schema("text_chunk.v1.schema.json", bad_order)
    with pytest.raises(ValueError, match="char_end"):
        _validate_chunk_runtime(bad_order)


def test_negative_invalid_evidence_reference() -> None:
    """Reject malformed EvidenceReference and unauthorized evidence_id citations."""
    qa = json.loads((EXAMPLES_DIR / "qa_pipeline_example.v1.json").read_text(encoding="utf-8"))
    bad_schema_ev = copy.deepcopy(qa)
    del bad_schema_ev["citations"][0]["evidence"]["document_version"]
    with pytest.raises(ValidationError):
        _validate_schema("answer_response.v1.schema.json", bad_schema_ev)

    bad_runtime_ev = copy.deepcopy(qa)
    with pytest.raises(ValueError, match="unauthorized"):
        _validate_answer_runtime(bad_runtime_ev, authorized_evidence_ids=set())


def test_negative_duplicate_identifiers() -> None:
    """Reject duplicate claim_id or citation_index values."""
    qa = json.loads((EXAMPLES_DIR / "qa_pipeline_example.v1.json").read_text(encoding="utf-8"))
    dup_claims = copy.deepcopy(qa)
    dup_claims["retained_claims"].append(copy.deepcopy(qa["retained_claims"][0]))
    with pytest.raises(ValueError, match="Duplicate claim_id"):
        _validate_answer_runtime(dup_claims, authorized_evidence_ids={"ev_001"})


def test_negative_inconsistent_abstention_state() -> None:
    """Reject abstained=true paired with answered outcome or missing abstention_reason."""
    qa = json.loads((EXAMPLES_DIR / "qa_pipeline_example.v1.json").read_text(encoding="utf-8"))
    bad_abstain = copy.deepcopy(qa)
    bad_abstain["abstained"] = True
    with pytest.raises(ValueError, match="answer_outcome"):
        _validate_answer_runtime(bad_abstain, authorized_evidence_ids={"ev_001"})


def test_negative_missing_cloud_sync_consent() -> None:
    """Reject cloud_synced workspace without sync_consent_granted=true and timestamp."""
    no_consent = {
        "contract_version": "1.0.0",
        "workspace_id": "ws_cloud_002",
        "privacy_mode": "cloud_synced",
        "sync_consent_granted": False,
        "sync_consent_timestamp": None,
    }
    with pytest.raises(ValidationError):
        _validate_schema("workspace_privacy_mode.v1.schema.json", no_consent)


def test_negative_unsupported_claim_retained_and_verifier_failure() -> None:
    """Reject unsupported claims in retained_claims and verifier_failed with state=supported."""
    qa = json.loads((EXAMPLES_DIR / "qa_pipeline_example.v1.json").read_text(encoding="utf-8"))
    unsupported = copy.deepcopy(qa)
    unsupported["verifications"][0]["state"] = "insufficient"
    with pytest.raises(ValueError, match="not verified as supported"):
        _validate_answer_runtime(unsupported, authorized_evidence_ids={"ev_001"})

    bad_verifier = copy.deepcopy(qa["verifications"][0])
    bad_verifier["verifier_failed"] = True
    bad_verifier["state"] = "supported"
    with pytest.raises(ValidationError):
        _validate_schema("verification_result.v1.schema.json", bad_verifier)


def test_negative_user_question_request_cannot_bypass_verification_or_abstention() -> None:
    """Reject client-supplied enable_verification or allow_abstention overrides on QuestionRequest."""
    bundle = json.loads(
        (EXAMPLES_DIR / "ingestion_and_privacy_example.v1.json").read_text(encoding="utf-8")
    )
    for forbidden_flag in ("enable_verification", "allow_abstention"):
        bad_req = copy.deepcopy(bundle["question_request"])
        bad_req["processing_options"][forbidden_flag] = False
        with pytest.raises(ValidationError):
            _validate_schema("question_request.v1.schema.json", bad_req)


def test_negative_contradicted_claim_or_unverified_citation_rejected() -> None:
    """Reject contradicted claims and citations pointing to unverified evidence."""
    qa = json.loads((EXAMPLES_DIR / "qa_pipeline_example.v1.json").read_text(encoding="utf-8"))
    contradicted = copy.deepcopy(qa)
    contradicted["verifications"][0]["state"] = "contradicted"
    with pytest.raises(ValueError, match="not verified as supported"):
        _validate_answer_runtime(contradicted, authorized_evidence_ids={"ev_001"})

    invalid_ev = copy.deepcopy(qa)
    invalid_ev["verifications"][0]["evidence_ids_valid"] = False
    with pytest.raises(ValueError, match="not verified as supported"):
        _validate_answer_runtime(invalid_ev, authorized_evidence_ids={"ev_001"})
