# Phase 1 Platform Integration & Boundary Notes

> **Historical record:** This document captures the Phase 1 integration baseline prior to Phase 2 local-private implementation. For current backend architecture, APIs, configuration, security boundaries, extraction persistence, and validation instructions, see [backend/README.md](../README.md).

## 1. Typed Shared Contract Locations (v1.0.0)
- **JSON Schema Source of Truth:** `contracts/schemas/*.v1.schema.json` (read-only protected)
- **Backend Pydantic Models:** `backend/app/schemas/contracts.py` (`ContractModel`)
- **Backend Runtime Validators:** `backend/app/schemas/validators.py`
- **Frontend TypeScript Types:** `frontend/src/types/contracts.ts`
- **Member 1 Intelligence Models (`origin/feature/intelligence`):** `intelligence/pipeline/contracts.py` (`StrictContractModel`)

## 2. Intelligence Adapter Boundary
- **Platform Protocol:** `backend/app/services/intelligence_boundary.py` (`IntelligenceAdapter`)
- **Production-Safe Default:** `UnconfiguredIntelligenceAdapter` (`INTELLIGENCE_PROVIDER_MODE=disabled`), returning HTTP 503 (`INTELLIGENCE_PROVIDER_UNAVAILABLE`).
- **Development Test Adapter:** `DeterministicTestIntelligenceAdapter` (`INTELLIGENCE_PROVIDER_MODE=deterministic_test`), forbidden when `APP_ENV=production`. Returns synthetic v1.0.0 fixtures only; never represents real AI inference.
- **Member 1 Test Adapter (`origin/feature/intelligence`):** `intelligence.testing.DeterministicTestQAPipeline` and `build_synthetic_ingestion_bundle` / `build_synthetic_answer_response`.

## 3. Verified Platform-to-Intelligence Integration Mapping

Inspected against `origin/feature/intelligence` (`75eb11cf4b61945bfbb37ace9a1583dad68c6180`, `intelligence/pipeline/orchestrator.py`, `contracts.py`, `errors.py`, `README.md`).

### 3.1 Ownership Split
- **Platform (`backend/`, `local_runtime/`, `worker/`):** Owns authentication, workspace authorization, file storage, internal PDF path resolution, metadata persistence, `ProcessingJob` lifecycle (`pending -> processing -> ready | failed`), and HTTP/API error formatting.
- **Intelligence (`intelligence/`):** Owns PDF text extraction, normalization, page-aware chunking, embedding generation, retrieval, structured claim generation, verification, abstention, and citation resolution.

### 3.2 Document Ingestion Mapping
- **Platform Input:** `DocumentIngestionRequest(workspace_id, document_id, document_version, privacy_mode, filename, mime_type, sha256)`.
- **Authorization & Path Resolution (Platform-Owned):** Before invoking `intelligence/`, the platform must authenticate the caller (in `cloud_synced`), verify workspace ownership, validate `document_id` and `document_version >= 1`, and resolve the trusted internal `pdf_path: Path` via `FileStorageBackend`. Internal paths are never exposed in `DocumentMetadata`.
- **Phase 2 Extraction-Only Execution:**
  - Platform maps `(pdf_path, document_id, document_version)` to `IntelligenceOrchestrator.extract_and_chunk_document(pdf_path, document_id, document_version) -> tuple[list[PageExtraction], list[TextChunk]]`.
- **Phase 3+ Full Ingestion Execution:**
  - Platform maps `(pdf_path, document_id, document_version)` to `IntelligenceOrchestrator.ingest_document(pdf_path, document_id, document_version) -> tuple[list[PageExtraction], list[TextChunk], list[list[float]]]`.
- **Sync vs. Background Job Lifecycle:**
  - `IntelligenceOrchestrator` methods are **synchronous** Python calls.
  - Platform (`backend/` + `worker/jobs/interfaces.py`) creates and owns the `ProcessingJob` record, transitions `pending -> processing -> ready | failed` using `validate_processing_job_transition()`, and executes the synchronous intelligence call inside a background worker / thread pool.

### 3.3 Question Answering Mapping
- **Authorization Before Retrieval (Platform-Owned):** Client-supplied `QuestionRequest.workspace_id` and `QuestionRequest.document_ids` are **not** proof of authorization. In Phases 3+, the platform must verify workspace membership and resolve authorized `document_ids` and `document_versions` before invoking retrieval.
- **Request/Response Conversion:**
  - `backend.app.schemas.contracts.QuestionRequest` and `intelligence.pipeline.contracts.QuestionRequest` share identical v1.0.0 JSON field names, types, and `extra="forbid"` rules.
  - `AnswerResponse` is converted via `model_dump(mode="json")` / `model_validate(...)` across the boundary, followed by `validate_answer_response_invariants()` (platform) / `validate_verified_answer()` (intelligence).

### 3.4 Intelligence Exception Mapping to `ErrorResponse`
| Intelligence Exception (`intelligence.pipeline.errors`) | Platform Error / HTTP Status | `ErrorResponse` Mapping |
| :--- | :--- | :--- |
| `NotImplementedCapabilityError` | `501` / `503` `ProviderUnavailableError` | `error_code="CAPABILITY_NOT_IMPLEMENTED"`, `retryable=False` |
| `ProviderUnavailableError` | `503` `ProviderUnavailableError` | `error_code="INTELLIGENCE_PROVIDER_UNAVAILABLE"`, `retryable=True` |
| `ContractValidationError` | `422` `ValidationPlatformError` | `error_code="CONTRACT_VALIDATION_FAILED"`, `retryable=False` |
| `InvalidEvidenceReferenceError` | `403` / `422` `ValidationPlatformError` | `error_code="UNAUTHORIZED_EVIDENCE_REFERENCE"`, `retryable=False` |
| `ExtractionError` | `422` `ValidationPlatformError` | `error_code="PDF_EXTRACTION_FAILED"`, `retryable=False` |

All mapped `ErrorResponse` payloads omit stack traces, secrets, and internal filesystem paths.

## 4. Privacy & Local Companion Security Boundaries
- **Local-Private Mode (`local_private`):** `resolve_runtime_target()` permits only loopback URLs (`127.0.0.1`, `localhost`, `::1`) over `http`/`https`. Hosted routing is rejected with `LOCAL_PRIVATE_HOSTED_ROUTING_BLOCKED`.
- **Cloud-Synced Mode (`cloud_synced`):** Requires `sync_consent_granted=true`, `sync_consent_timestamp`, and configured `cloud_api_base_url`.
- **Deferred Production Enforcement Boundaries:**
  - Offline privacy is not yet complete in Phase 1 (routing validation is a boundary guard; full local companion process isolation, `Origin`/`Host` header enforcement, and per-session localhost bearer tokens in `local_runtime/service/boundary.py` are deferred to Phase 2+/9).
  - Outbound HTTP redirect policies and Supabase JWT + RLS workspace authorization are deferred to Phases 2/8.

## 5. Remaining Integration Requirements
1. **Cross-branch package import:** `intelligence/` is currently on `feature/intelligence` and not yet merged to `main`; platform tests use `DeterministicTestIntelligenceAdapter` until joint integration.
2. **Stage progress callbacks:** `IntelligenceOrchestrator.ingest_document` is synchronous without progress callbacks; intermediate `ProcessingStage` updates (`extracting` -> `chunking` -> `embedding`) will need either stage hooks or `extract_and_chunk_document` composition in Phases 2–3.
3. **Authorized scope parameters on `QAPipeline.answer_question`:** `IntelligenceOrchestrator.answer_question(request)` currently takes only `QuestionRequest`; in Phases 3+, platform and intelligence must align on how authorized `document_versions` and `trusted_evidence_by_id` are passed into retrieval/verification.
