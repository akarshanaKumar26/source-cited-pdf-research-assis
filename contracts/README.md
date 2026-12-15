# Shared Interface Contracts (v1 Draft)

> **Status:** `1.0.0-draft` — Foundation draft pending joint review by Member 1 (`feature/intelligence`) and Member 2 (`feature/platform`). Do not build full application logic around unreviewed assumptions.

## Purpose

These contracts define the shared data structures exchanged between `frontend/`, `backend/`, `intelligence/`, `local_runtime/`, and `worker/`. Both `local_private` and `cloud_synced` runtimes must use these exact schemas.

## Core Invariants

1. **Deterministic Evidence Traceability:** Every evidence reference (`EvidenceReference`) must preserve:
   - `evidence_id`
   - `document_id`
   - `chunk_id`
   - `page_number` (1-indexed PDF page number)
   - `original_text`
2. **Enumerated States:**
   - **Workspace Privacy Modes:** `local_private`, `cloud_synced`
   - **Document Processing States:** `pending`, `processing`, `ready`, `failed`
   - **Verification States:** `supported`, `contradicted`, `insufficient`

## Schema Index (`contracts/schemas/`)

- `common.v1.schema.json` — Shared enums (`WorkspacePrivacyMode`, `DocumentProcessingState`, `VerificationState`) and `EvidenceReference`
- `document_metadata.v1.schema.json` — Document record and lifecycle state
- `page_extraction.v1.schema.json` — Per-page extracted text from a PDF
- `text_chunk.v1.schema.json` — Page-aware text chunk for embedding & retrieval
- `retrieved_evidence.v1.schema.json` — Ranked retrieval hit with deterministic `evidence_id`
- `generated_claim.v1.schema.json` — Atomic claim produced by the answer generator
- `verification_result.v1.schema.json` — Claim-level verification outcome
- `citation_reference.v1.schema.json` — Verified citation attached to an answer
- `answer_response.v1.schema.json` — Full QA response including claims, citations, and abstention metadata
- `processing_job.v1.schema.json` — Asynchronous ingestion/indexing job record

## Examples (`contracts/examples/`)

- `qa_pipeline_example.v1.json` — Minimal synthetic example illustrating the contract shapes (not a real research output).
