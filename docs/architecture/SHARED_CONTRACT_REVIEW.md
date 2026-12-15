# Shared Contract Review (`v1.0.0-draft`)

- **Scope Reviewed:** `contracts/README.md`, all 11 files in `contracts/schemas/`, and `contracts/examples/qa_pipeline_example.v1.json`.
- **Schema Draft Version:** `1.0.0-draft` (JSON Schema Draft `2020-12`).
- **Status:** Foundation draft — **not finalized or modified** in this review.

---

## 1. Contract Inventory & Field-Level Analysis

### 1.1 `contracts/schemas/common.v1.schema.json`
- **Purpose:** Shared primitive definitions (`$defs`) referenced across all v1 contracts.
- **Definitions & Types:**
  - `ContractVersion`: `string`, `const: "1.0.0-draft"`
  - `WorkspacePrivacyMode`: `string`, enum `["local_private", "cloud_synced"]`
  - `DocumentProcessingState`: `string`, enum `["pending", "processing", "ready", "failed"]`
  - `VerificationState`: `string`, enum `["supported", "contradicted", "insufficient"]`
  - `EvidenceReference`: `object` (`additionalProperties: false`)
    - Required: `evidence_id` (`string`, `minLength: 1`), `document_id` (`string`, `minLength: 1`), `chunk_id` (`string`, `minLength: 1`), `page_number` (`integer`, `minimum: 1`), `original_text` (`string`, `minLength: 1`)
    - Optional: none
- **Producing / Consuming Modules:** Shared by `backend/`, `intelligence/`, `local_runtime/`, `worker/`, and `frontend/`.
- **Inconsistencies / Gaps:** None in `common.v1.schema.json` itself; serves as the single source of truth for evidence provenance.

### 1.2 `contracts/schemas/document_metadata.v1.schema.json`
- **Purpose:** Tracks uploaded PDF document identity, integrity hash, lifecycle state, and workspace privacy mode.
- **Required Fields:** `contract_version` (`$ref`), `document_id` (`string`, minLength 1), `workspace_id` (`string`, minLength 1), `privacy_mode` (`WorkspacePrivacyMode`), `filename` (`string`, minLength 1), `sha256` (`string`, `^[a-f0-9]{64}$`), `page_count` (`integer`, min 0), `processing_state` (`DocumentProcessingState`), `created_at` (`string`, `date-time`).
- **Optional Fields:** `file_size_bytes` (`integer`, min 0), `error_message` (`string | null`), `updated_at` (`string | null`, `date-time`).
- **References:** `common.v1.schema.json#/$defs/{ContractVersion, WorkspacePrivacyMode, DocumentProcessingState}`.
- **Producing / Consuming:** Produced by `backend/` & `local_runtime/`; consumed by `frontend/`, `worker/`, `intelligence/`.
- **Gaps:** Lacks `document_version` (integer/string) for re-uploads/re-indexing, `mime_type`, and `storage_uri` / `owner_user_id` (needed for `cloud_synced` Supabase RLS).

### 1.3 `contracts/schemas/page_extraction.v1.schema.json`
- **Purpose:** Represents raw and normalized text extracted from a single physical PDF page.
- **Required Fields:** `contract_version`, `document_id` (`string`, minLength 1), `page_number` (`integer`, min 1), `raw_text` (`string`), `normalized_text` (`string`), `extractor_name` (`string`).
- **Optional Fields:** `char_count` (`integer`, min 0).
- **References:** `common.v1.schema.json#/$defs/ContractVersion`.
- **Producing / Consuming:** Produced by `intelligence/ingestion/` & `intelligence/preprocessing/`; consumed by `intelligence/chunking/`.
- **Gaps:** Lacks `extractor_version`, `is_empty_or_scanned` flag (helpful when OCR is deferred), and `page_width`/`page_height` if coordinate highlighting is later added in PDF.js.

### 1.4 `contracts/schemas/text_chunk.v1.schema.json`
- **Purpose:** Page-aware chunk ready for embedding and sparse/dense indexing.
- **Required Fields:** `contract_version`, `chunk_id` (`string`, minLength 1), `document_id` (`string`, minLength 1), `page_number` (`integer`, min 1), `chunk_index` (`integer`, min 0), `text` (`string`, minLength 1), `token_count` (`integer`, min 0).
- **Optional Fields:** `char_start` (`integer`, min 0), `char_end` (`integer`, min 0).
- **References:** `common.v1.schema.json#/$defs/ContractVersion`.
- **Producing / Consuming:** Produced by `intelligence/chunking/`; consumed by `intelligence/embeddings/`, `intelligence/retrieval/`, `backend/`.
- **Gaps:** Lacks `tokenizer_name` / `embedding_model_id` metadata and `char_end >= char_start` invariant (JSON Schema cannot enforce cross-field numeric comparison without `if/then` or Pydantic validator).

### 1.5 `contracts/schemas/retrieved_evidence.v1.schema.json`
- **Purpose:** Ranked retrieval hit passed to answer generation and verification.
- **Required Fields:** `contract_version`, `evidence` (`EvidenceReference`), `retrieval_method` (`enum: ["dense", "sparse", "hybrid_rrf"]`), `score` (`number`), `rank` (`integer`, min 1).
- **Optional Fields:** none.
- **References:** `common.v1.schema.json#/$defs/{ContractVersion, EvidenceReference}`.
- **Producing / Consuming:** Produced by `intelligence/retrieval/`; consumed by `intelligence/generation/`, `intelligence/verification/`, `intelligence/citations/`.
- **Gaps:** `score` semantics differ across `dense` (cosine/L2), `sparse` (BM25), and `hybrid_rrf` (RRF score); lacks optional `query_id` or `retrieval_config_id` for research reproducibility.

### 1.6 `contracts/schemas/generated_claim.v1.schema.json`
- **Purpose:** Atomic factual claim produced by the answer generator with cited evidence IDs.
- **Required Fields:** `contract_version`, `claim_id` (`string`, minLength 1), `claim_text` (`string`, minLength 1), `cited_evidence_ids` (`array<string>`).
- **Optional Fields:** none.
- **References:** `common.v1.schema.json#/$defs/ContractVersion`.
- **Producing / Consuming:** Produced by `intelligence/generation/`; consumed by `intelligence/verification/`, `intelligence/citations/`.
- **Gaps:** `cited_evidence_ids` allows an empty array (`minItems` not set); this may be intentional for unsupported-claim detection in Group A/B experiments, so it should be explicitly documented during Phase 1 finalization.

### 1.7 `contracts/schemas/verification_result.v1.schema.json`
- **Purpose:** Claim-level verification outcome combining deterministic ID validation and NLI/LLM verification.
- **Required Fields:** `contract_version`, `claim_id` (`string`, minLength 1), `state` (`VerificationState`), `evidence_ids_valid` (`boolean`), `checked_evidence_ids` (`array<string>`).
- **Optional Fields:** `rationale` (`string | null`).
- **References:** `common.v1.schema.json#/$defs/{ContractVersion, VerificationState}`.
- **Producing / Consuming:** Produced by `intelligence/verification/` & `intelligence/citations/`; consumed by `intelligence/abstention/`, `backend/`, `research/evaluation/`.
- **Gaps:** Lacks `verifier_model` and `verification_latency_ms` fields needed for Phase 7 verification overhead metrics.

### 1.8 `contracts/schemas/citation_reference.v1.schema.json`
- **Purpose:** Verified inline citation linking a claim to an exact `EvidenceReference`.
- **Required Fields:** `contract_version`, `citation_index` (`integer`, min 1), `claim_id` (`string`, minLength 1), `evidence` (`EvidenceReference`).
- **Optional Fields:** none.
- **References:** `common.v1.schema.json#/$defs/{ContractVersion, EvidenceReference}`.
- **Producing / Consuming:** Produced by `intelligence/citations/`; consumed by `backend/`, `frontend/` (PDF.js navigation).

### 1.9 `contracts/schemas/answer_response.v1.schema.json`
- **Purpose:** End-to-end QA response returned to the application layer and UI.
- **Required Fields:** `contract_version`, `query_id` (`string`, minLength 1), `workspace_id` (`string`, minLength 1), `privacy_mode` (`WorkspacePrivacyMode`), `abstained` (`boolean`), `answer_text` (`string`), `claims` (`array<GeneratedClaim>`), `verifications` (`array<VerificationResult>`), `citations` (`array<CitationReference>`).
- **Optional Fields:** `abstention_reason` (`string | null`).
- **References:** `common.v1.schema.json`, `generated_claim.v1.schema.json`, `verification_result.v1.schema.json`, `citation_reference.v1.schema.json`.
- **Producing / Consuming:** Produced by `intelligence/pipeline/` & `backend/`; consumed by `frontend/`, `research/evaluation/`.
- **Gaps:** Lacks `model_metadata` (generator model, verifier model, embedding model) and `timing_ms` (total latency, verification overhead) required for Phase 7 reproducibility. Also lacks a standardized `ErrorResponse` contract for API/pipeline failures.

### 1.10 `contracts/schemas/processing_job.v1.schema.json`
- **Purpose:** Tracks asynchronous document ingestion/indexing job lifecycle.
- **Required Fields:** `contract_version`, `job_id`, `document_id`, `workspace_id`, `status` (`DocumentProcessingState`), `created_at` (`date-time`).
- **Optional Fields:** `error_message` (`string | null`), `completed_at` (`string | null`, `date-time`).
- **References:** `common.v1.schema.json#/$defs/{ContractVersion, DocumentProcessingState}`.
- **Producing / Consuming:** Produced by `backend/`, `worker/`, `local_runtime/`; consumed by `frontend/`.
- **Gaps:** Lacks `started_at` and `stage` (e.g., `extracting`, `chunking`, `embedding`, `indexing`).

### 1.11 `contracts/schemas/workspace_privacy_mode.v1.schema.json`
- **Purpose:** Records workspace privacy mode and explicit cloud synchronization consent.
- **Required Fields:** `contract_version`, `workspace_id`, `privacy_mode` (`WorkspacePrivacyMode`), `sync_consent_granted` (`boolean`).
- **Optional Fields:** `sync_consent_timestamp` (`string | null`, `date-time`).
- **Gaps:** Does not enforce that `sync_consent_granted` must be `true` when `privacy_mode == "cloud_synced"`, nor does it capture `consent_user_id` or `external_inference_consent`.

---

## 2. Synthetic Example Conformance Check

- **File Checked:** `contracts/examples/qa_pipeline_example.v1.json` against `contracts/schemas/answer_response.v1.schema.json`.
- **Method:** Python structural inspection (`jsonschema` is not installed in `.venv`).
- **Finding:** All 9 required fields of `AnswerResponse` are present with valid types and enums, **except** the example includes an extra top-level `"note"` key (`"Synthetic contract shape example only — not real inference output."`) while `answer_response.v1.schema.json` specifies `"additionalProperties": false`. This should be removed or relocated when contracts are finalized in Phase 1.

---

## 3. Summary of Missing Contracts & Phase 1 Recommendations

1. **Missing `error_response.v1.schema.json`:** Standardized API/pipeline error envelope (`error_code`, `message`, `details`, `request_id`).
2. **Missing `experiment_metadata.v1.schema.json` / `model_metadata`:** Needed on `AnswerResponse` (or a sibling contract) for Phase 7 reproducibility (`experiment_group`, `generator_model`, `verifier_model`, `embedding_model`, `retrieval_params`, `latency_ms`).
3. **Document Versioning:** Add `document_version` to `DocumentMetadata` and `TextChunk` if documents can be re-ingested.
4. **Supabase / Auth Fields:** Add `owner_id` / `tenant_id` considerations for `cloud_synced` metadata in Phase 1/8.
