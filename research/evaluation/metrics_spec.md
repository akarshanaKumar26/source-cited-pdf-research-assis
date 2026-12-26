# Evaluation Metrics & Undefined-Case Specification (P7-R1)

**Rule on Undefined Metrics:** When a denominator is `0` (e.g., no unanswerable questions for `abstention_recall`, no abstentions for `abstention_precision`, no retained claims for `citation_coverage`), the metric MUST return `None` (`null` in JSON, empty/NA in CSV) — **never** silently assign `0.0`.

## 1. Experiment Configurations
- **A:** Dense RAG without separate verification (`enable_verification=false`, `allow_abstention=false`).
- **B:** Dense RAG with independently prompted abstention (`enable_verification=false`, `allow_abstention=true`).
- **C:** Dense RAG with independent claim verification & selective answering (`enable_verification=true`, `allow_abstention=true`).
- **D:** Hybrid RRF RAG with independent claim verification & selective answering (`enable_verification=true`, `allow_abstention=true`).
- **E (Exploratory):** Dense verified RAG with bounded answer recovery (`recovery_enabled=true`).

## 2. Retrieval Metrics
- **Evidence Recall@k ($k \in \{1, 3, 5\}$):** For queries with $\ge 1$ gold supporting page/excerpt, fraction of gold evidence items matched in top-$k$ retrieved hits. Undefined (`None`) for `unanswerable` queries with 0 gold evidence items.
- **Mean Reciprocal Rank (MRR):** $\frac{1}{|Q_{\text{ans}}|} \sum_{q \in Q_{\text{ans}}} \frac{1}{\text{rank}_q}$, where $\text{rank}_q$ is the 1-based rank of the first gold-matching hit (`0` contribution if none retrieved).
- **Retrieval Latency (`retrieval_ms`):** Wall-clock ms for query embedding + index search (+ RRF fusion for D).

## 3. Answer Quality Metrics
- **Answer Correctness:** Fraction of non-abstained answers (or all queries when scored end-to-end; both conditional and unconditional reported explicitly) matching `reference_answer` and `required_answer_components` within `numerical_tolerance`.
- **Answer Completeness:** Mean fraction of `atomic_reference_claims` covered by non-abstained answers.
- **Unsupported Claim Rate:** $\frac{\text{\# retained claims not entailed by cited evidence}}{\text{\# retained claims}}$ (undefined if 0 retained claims).
- **Supported Claim Precision / Recall:** Precision = $\frac{\text{TP}_{\text{claims}}}{\text{\# retained claims}}$; Recall = $\frac{\text{TP}_{\text{claims}}}{\text{\# atomic\_reference\_claims}}$.

## 4. Citation Quality Metrics *(Distinct from Semantic Support)*
- **Citation-Reference Validity:** Fraction of citations whose `evidence_id`, `document_id`, `document_version`, `chunk_id`, `page_number`, and `original_text` resolve deterministically to an authorized retrieved chunk.
- **Semantic Citation Support:** Fraction of cited claims actually entailed (`supported`) by their cited `original_text` excerpt. *(Valid reference $\neq$ semantic support.)*
- **Citation Coverage:** Fraction of retained claims carrying $\ge 1$ valid citation.
- **Page-Level Evidence Accuracy:** Fraction of cited `page_number`s matching gold `supporting_evidence` pages on answerable queries.

## 5. Verification Metrics (Claim-Level NLI)
- **Claim-Level Accuracy, Confusion Matrix (3×3: `supported`, `contradicted`, `insufficient`), Per-Class Precision/Recall/F1, Macro F1.**
- **False Acceptance Rate:** Fraction of non-supported gold claims (`contradicted` or `insufficient`) predicted as `supported`.
- **False Rejection Rate:** Fraction of `supported` gold claims predicted as `contradicted` or `insufficient`.

## 6. Abstention Metrics
- **Abstention Precision:** $\frac{\text{abstained on unanswerable/unsupported}}{\text{total abstained}}$ (`None` if 0 abstained).
- **Abstention Recall:** $\frac{\text{abstained on unanswerable}}{\text{total unanswerable}}$ (`None` if 0 unanswerable).
- **False Abstention Rate:** $\frac{\text{abstained on answerable}}{\text{total answerable}}$ (`None` if 0 answerable).
- **Answer Coverage:** $\frac{\text{non-abstained queries}}{\text{total queries}}$.
- **Selective Risk:** $\frac{\text{incorrect non-abstained answers}}{\text{non-abstained answers}}$ (`None` if 0 non-abstained).

## 7. Performance & Recovery Metrics
- **Performance:** Cold vs. warm latency, `retrieval_ms`, `generation_ms`, `verification_ms`, `recovery_ms`, `total_ms`, peak RAM (MiB), peak VRAM (MiB, where measurable).
- **Recovery (Exploratory Group E):** `recovery_attempt_rate` ($\frac{\text{attempted}}{\text{total}}$), `recovery_success_rate` ($\frac{\text{recovered to correct answered}}{\text{attempted}}$, `None` if 0 attempted), `recovery_induced_false_acceptance` ($\frac{\text{recovered with unsupported/incorrect claim}}{\text{attempted}}$).
