# Intelligence Package (`intelligence/`) — Integration Boundary (Phase 1)

Reusable, framework-independent Python package implementing the shared contracts (`1.0.0`) for `local_private` execution, `cloud_synced` execution, and research experiments.

## 1. Environment & Dependencies

- **Target Runtime:** Python `3.12` (verified in `intelligence/.venv` with `Python 3.12.10`).
- **Phase 1 Lightweight Dependencies (`intelligence/requirements-phase1.txt`):** `pydantic>=2.9.0,<3.0.0`.
- **Planned ML/PDF Dependencies (`intelligence/requirements.txt`, Phases 2–3):** `pymupdf>=1.24.0`, `sentence-transformers>=3.0.0`, `faiss-cpu>=1.8.0`, `rank-bm25>=0.2.2`.

## 2. Public Orchestration Signatures (`intelligence.pipeline.orchestrator`)

### Document Ingestion
```python
def ingest_document(
    self,
    pdf_path: Path,
    document_id: str,
    document_version: int,
) -> tuple[list[PageExtraction], list[TextChunk], list[list[float]]]: ...
```
- **Contract Version:** `1.0.0`
- **Execution:** Synchronous in Phase 1 (async/worker wrapping handled by `backend/` or `worker/`).
- **Errors:** Raises `NotImplementedCapabilityError` in Phase 1; `ExtractionError` / `ContractValidationError` in Phase 2+.

### Question Answering
```python
def answer_question(
    self,
    request: QuestionRequest,
) -> AnswerResponse: ...
```
- **Contract Version:** `1.0.0`
- **Safeguard:** `QuestionRequest.processing_options` does not allow bypassing claim verification or controlled abstention.
- **Errors:** Raises `NotImplementedCapabilityError` in Phase 1; `ProviderUnavailableError`, `InvalidEvidenceReferenceError`, or `ContractValidationError` in Phase 3+.

## 3. Reusable Runtime Validators (`intelligence.pipeline.contracts`)

- `validate_chunk_sequence(chunks)` — enforces `chunk_id` uniqueness and `char_end >= char_start`.
- `validate_evidence_set(evidence_items)` — enforces `evidence_id` uniqueness and returns trusted lookup map.
- `validate_verified_answer(answer, authorized_evidence_ids)` — enforces `abstained == (answer_outcome == "abstained")`, verified-only `retained_claims`, and authorized `citations`.

## 4. Deterministic Test Adapters for Member 2 (`intelligence.testing`)

Member 2 (`backend/`, `local_runtime/`, `worker/`) can develop and test without installing PyTorch, FAISS, PyMuPDF, or Ollama:

```python
from intelligence.testing import (
    DeterministicTestQAPipeline,
    build_synthetic_answer_response,
    build_synthetic_ingestion_bundle,
)

pipeline = DeterministicTestQAPipeline(scenario="partial_answer")
response = pipeline.answer_question(request)
```

Available scenarios: `successful_ingestion`, `supported_claim`, `insufficient_evidence`, `contradicted_claim`, `partial_answer`, `full_abstention`, `invalid_evidence_reference`, `provider_failure`.
