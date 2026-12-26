/**
 * TypeScript representations of approved v1.0.0 shared contracts.
 * Source of truth: contracts/schemas/*.v1.schema.json
 */

export type ContractVersion = "1.0.0";

export type WorkspacePrivacyMode = "local_private" | "cloud_synced";

export type DocumentProcessingState =
  | "pending"
  | "processing"
  | "ready"
  | "failed";

export type ProcessingStage =
  | "queued"
  | "extracting"
  | "normalizing"
  | "chunking"
  | "embedding"
  | "indexing"
  | "completed"
  | "failed";

export type VerificationState = "supported" | "contradicted" | "insufficient";

export type AnswerOutcome = "answered" | "partially_answered" | "abstained";

export type AbstentionReason =
  | "no_relevant_evidence"
  | "insufficient_evidence"
  | "all_claims_unsupported"
  | "contradictory_evidence"
  | "invalid_citations_detected"
  | "verifier_unavailable";

export type RetrievalMethod = "dense" | "sparse" | "hybrid_rrf";

export interface EvidenceReference {
  evidence_id: string;
  document_id: string;
  document_version: number;
  chunk_id: string;
  page_number: number;
  original_text: string;
}

export interface ErrorResponse {
  contract_version: ContractVersion;
  error_code: string;
  message: string;
  request_id?: string | null;
  retryable?: boolean;
}

export interface WorkspacePrivacyConfig {
  contract_version: ContractVersion;
  workspace_id: string;
  privacy_mode: WorkspacePrivacyMode;
  sync_consent_granted: boolean;
  sync_consent_timestamp?: string | null;
}

export interface DocumentMetadata {
  contract_version: ContractVersion;
  document_id: string;
  document_version: number;
  workspace_id: string;
  owner_id?: string | null;
  privacy_mode: WorkspacePrivacyMode;
  filename: string;
  mime_type: string;
  sha256: string;
  file_size_bytes?: number | null;
  page_count: number;
  processing_state: DocumentProcessingState;
  error_message?: string | null;
  created_at: string;
  updated_at?: string | null;
}

export interface QuestionProcessingOptions {
  top_k?: number;
  retrieval_method?: RetrievalMethod;
}

export interface QuestionRequest {
  contract_version: ContractVersion;
  query_id: string;
  workspace_id: string;
  privacy_mode: WorkspacePrivacyMode;
  question_text: string;
  document_ids?: string[];
  processing_options?: QuestionProcessingOptions;
}

export interface GeneratedClaim {
  contract_version: ContractVersion;
  claim_id: string;
  claim_text: string;
  cited_evidence_ids: string[];
}

export interface VerificationResult {
  contract_version: ContractVersion;
  claim_id: string;
  state: VerificationState;
  evidence_ids_valid: boolean;
  checked_evidence_ids: string[];
  verifier_model_id: string;
  verification_latency_ms: number;
  verifier_failed: boolean;
  failure_reason?: string | null;
  rationale?: string | null;
}

export interface CitationReference {
  contract_version: ContractVersion;
  citation_index: number;
  claim_id: string;
  evidence: EvidenceReference;
}

export interface AnswerModelMetadata {
  generator_model_id: string;
  verifier_model_id: string;
  embedding_model_id: string;
  prompt_version: string;
}

export interface AnswerLatencyMs {
  retrieval_ms: number;
  generation_ms: number;
  verification_ms: number;
  total_ms: number;
}

export interface AnswerResponse {
  contract_version: ContractVersion;
  query_id: string;
  workspace_id: string;
  privacy_mode: WorkspacePrivacyMode;
  answer_outcome: AnswerOutcome;
  abstained: boolean;
  abstention_reason?: AbstentionReason | null;
  abstention_detail?: string | null;
  answer_text: string;
  raw_claims_count?: number;
  retained_claims: GeneratedClaim[];
  verifications: VerificationResult[];
  citations: CitationReference[];
  model_metadata: AnswerModelMetadata;
  latency_ms: AnswerLatencyMs;
}

export interface ProcessingJob {
  contract_version: ContractVersion;
  job_id: string;
  document_id: string;
  document_version: number;
  workspace_id: string;
  status: DocumentProcessingState;
  stage: ProcessingStage;
  error?: ErrorResponse | null;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
}

export interface WorkspaceResponse {
  contract_version: ContractVersion;
  workspace_id: string;
  name: string;
  description?: string | null;
  privacy_mode: WorkspacePrivacyMode;
  sync_consent_granted: boolean;
  sync_consent_timestamp?: string | null;
  created_at: string;
  updated_at: string;
}

export interface WorkspaceListResponse {
  workspaces: WorkspaceResponse[];
  total: number;
}

export interface WorkspaceCreateRequest {
  name: string;
  description?: string | null;
  privacy_mode?: WorkspacePrivacyMode;
}

export interface WorkspaceUpdateRequest {
  name?: string;
  description?: string | null;
}

export interface DocumentUploadResponse {
  document: DocumentMetadata;
  job: ProcessingJob;
}

export interface DocumentListResponse {
  documents: DocumentMetadata[];
  total: number;
}

export type MessageRole = "user" | "assistant";

export interface ConversationSummary {
  conversation_id: string;
  workspace_id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationMessageResponse {
  message_id: string;
  conversation_id: string;
  role: MessageRole;
  content: string;
  answer_payload?: AnswerResponse | null;
  created_at: string;
}

export interface ConversationDetailResponse extends ConversationSummary {
  messages: ConversationMessageResponse[];
}

export interface ConversationListResponse {
  conversations: ConversationSummary[];
  total: number;
}

export interface ConversationCreateRequest {
  title: string;
}

export interface ConversationQuestionSubmitRequest {
  content: string;
}

export interface ConversationQuestionSubmitResponse {
  user_message: ConversationMessageResponse;
  assistant_message: ConversationMessageResponse | null;
  qa_available: boolean;
  qa_error: ErrorResponse | null;
}
