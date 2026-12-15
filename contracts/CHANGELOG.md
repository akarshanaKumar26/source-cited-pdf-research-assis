# Contract Changelog

## `1.0.0` (2026-12-15) — Approved Integration Baseline

### Promoted & Safeguarded
- Promoted `ContractVersion` from `1.0.0-rc.1` to `1.0.0` across all 14 schemas and synthetic examples.
- **Verification & Abstention Safeguard:** Removed `enable_verification` and `allow_abstention` from user-facing `QuestionRequest.processing_options` so client requests cannot bypass verification or controlled abstention; moved research-only toggles to `ExperimentMetadata.experiment_options`.
- Documented that runtime invariants are mandatory reusable application functionality to be implemented in Phase 1 (test-only assertions in `tests/integration/test_contracts.py` are not production controls).

## `1.0.0-rc.1` (2026-12-15) — Release Candidate

### Added
- `error_response.v1.schema.json`: Safe user-facing error envelope (`error_code`, `message`, `request_id`, `retryable`).
- `experiment_metadata.v1.schema.json`: Reproducible experiment configuration, timing, and raw claim logging for Groups A–D.
- `question_request.v1.schema.json`: Structured query and processing options contract.
- `ProcessingStage`, `AnswerOutcome`, `AbstentionReason`, and `RetrievalMethod` enums in `common.v1.schema.json`.

### Changed
- Promoted `ContractVersion` from `1.0.0-draft` to `1.0.0-rc.1` across all schemas and examples.
- `EvidenceReference`: Added `document_version` (integer >= 1) and documented trusted server-resolved excerpt semantics.
- `DocumentMetadata`: Added `document_version`, `mime_type`, optional `owner_id`; explicitly excluded internal paths and privileged URLs.
- `PageExtraction`: Added `document_version`, `extractor_version`, `is_empty_text`, and heuristic `suspected_scanned`.
- `TextChunk`: Added `document_version`, `tokenizer_id`, `chunking_config_id`, required `char_start` and `char_end` relative to normalized page text.
- `RetrievedEvidence`: Added `query_id`, `retrieval_config_id`, and `score_semantics` enum.
- `VerificationResult`: Added `verifier_model_id`, `verification_latency_ms`, `verifier_failed`, `failure_reason`, and schema rule requiring `state == "insufficient"` when `verifier_failed` is true.
- `AnswerResponse`: Added `answer_outcome`, `abstention_detail`, `raw_claims_count`, renamed `claims` -> `retained_claims`, added `model_metadata` and `latency_ms`.
- `ProcessingJob`: Added `document_version`, `stage`, `started_at`, and structured `error` (`ErrorResponse | null`).
- `WorkspacePrivacyConfig`: Added `if/then` rules requiring `sync_consent_granted == true` and `sync_consent_timestamp` when `privacy_mode == "cloud_synced"`.
- `contracts/examples/qa_pipeline_example.v1.json`: Removed invalid top-level `"note"` key and updated to `1.0.0-rc.1`.

## `1.0.0-draft` (2026-12-15) — Initial Foundation Draft
- Initial 11 draft schemas and synthetic example created in Phase 0.
