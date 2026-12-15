# Shared Interface Contracts (`1.0.0`)

> **Status:** `1.0.0` (Approved Integration Baseline) — Future contract changes require joint approval from both members and supervising architect sign-off, with appropriate semantic versioning.

## 1. Core Invariants & Rules

1. **Deterministic Evidence Traceability:** Every `EvidenceReference` must preserve `evidence_id`, `document_id`, `document_version`, `chunk_id`, `page_number` (1-based physical PDF page), and `original_text` (a trusted server-resolved excerpt, never model-generated).
2. **Identifier Uniqueness & Integrity:**
   - `document_id` + `document_version` uniquely identifies an immutable document snapshot.
   - `chunk_id` is unique within a document version; `evidence_id` is unique within a query's retrieved evidence set.
   - `claim_id` is unique within an `AnswerResponse` or `ExperimentMetadata` record; `citation_index` is 1-based and unique within `AnswerResponse.citations`.
3. **Privacy Boundaries:**
   - `local_private` workspaces never transmit documents, chunks, embeddings, prompts, or answers to a hosted backend or Supabase.
   - `cloud_synced` requires `sync_consent_granted: true` and `sync_consent_timestamp` **plus** application-level authorization (schema validation alone is insufficient).
   - `DocumentMetadata` never exposes internal filesystem paths or privileged storage URLs.
4. **Error Handling:** `ErrorResponse` exposes only a stable `error_code`, safe user-facing `message`, and optional `request_id`/`retryable` flag—never secrets or stack traces.

## 2. Producer-Consumer Mapping

| Contract Schema | Producer(s) | Consumer(s) |
| :--- | :--- | :--- |
| `common.v1.schema.json` | Shared (`contracts/`) | All modules |
| `document_metadata.v1.schema.json` | `backend/`, `local_runtime/` | `frontend/`, `worker/`, `intelligence/` |
| `page_extraction.v1.schema.json` | `intelligence/ingestion/`, `intelligence/preprocessing/` | `intelligence/chunking/` |
| `text_chunk.v1.schema.json` | `intelligence/chunking/` | `intelligence/embeddings/`, `intelligence/retrieval/`, `backend/` |
| `retrieved_evidence.v1.schema.json` | `intelligence/retrieval/` | `intelligence/generation/`, `intelligence/verification/`, `intelligence/citations/` |
| `generated_claim.v1.schema.json` | `intelligence/generation/` | `intelligence/verification/`, `intelligence/citations/`, `research/` |
| `verification_result.v1.schema.json` | `intelligence/verification/`, `intelligence/citations/` | `intelligence/abstention/`, `backend/`, `research/evaluation/` |
| `citation_reference.v1.schema.json` | `intelligence/citations/` | `backend/`, `local_runtime/`, `frontend/` |
| `question_request.v1.schema.json` | `frontend/` | `backend/`, `local_runtime/`, `intelligence/pipeline/` |
| `answer_response.v1.schema.json` | `intelligence/pipeline/`, `backend/`, `local_runtime/` | `frontend/`, `research/evaluation/` |
| `processing_job.v1.schema.json` | `backend/`, `worker/`, `local_runtime/` | `frontend/` |
| `workspace_privacy_mode.v1.schema.json` | `backend/`, `local_runtime/` | `frontend/`, `backend/synchronization/` |
| `error_response.v1.schema.json` | `backend/`, `local_runtime/`, `worker/` | `frontend/`, `tests/` |
| `experiment_metadata.v1.schema.json` | `research/experiments/`, `intelligence/pipeline/` | `research/evaluation/`, `research/notebooks/` |

## 3. JSON Schema vs. Runtime Validation Split

- **JSON Schema (`Draft 2020-12`):** Field presence, primitive types, regex patterns (`sha256`, `error_code`), enum membership, `minimum`/`minLength`, `additionalProperties: false`, `verifier_failed -> state == "insufficient"`, and `cloud_synced -> sync_consent_granted & sync_consent_timestamp`.
- **Runtime / Application Validation (Mandatory in Phase 1):** Cross-field `char_end >= char_start`, `abstained == (answer_outcome == "abstained")`, verified-answer citation integrity (`retained_claims` must all have `state == "supported"` and `evidence_ids_valid == true`), duplicate ID checks across arrays, valid `ProcessingJob` state transitions (`pending -> processing -> ready | failed`), and workspace authorization checks.
  - **Note:** During Phase 0, these runtime invariants are exercised only by test helpers in `tests/integration/test_contracts.py`. Those test-only assertions are **not** implemented production security controls; reusable runtime validators must be implemented in Phase 1.
- **Verification & Abstention Safeguards:** User-facing `QuestionRequest` does not accept `enable_verification` or `allow_abstention` overrides. Research-only toggles belong exclusively in `ExperimentMetadata.experiment_options` for controlled experiment execution.
