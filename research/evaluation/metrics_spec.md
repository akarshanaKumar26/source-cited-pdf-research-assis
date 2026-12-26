# Evaluation Metrics & Mathematical Specification (P7-R1-F)

**Rule on Undefined Metrics:** Whenever a denominator is `0`, the metric MUST return `None` (`null` in JSON, empty/NA in CSV) — **never** silently assign `0.0`.  
**No Circular Ground Truth:** Never use the evaluated NLI model (`nli-deberta-v3-xsmall`) as the source of ground-truth judgments.

---

## 1. Metric Granularity & Averaging Levels
- **Question-level:** Computed once per `QuestionRequest` (`n` questions).
- **Claim-level:** Computed per retained atomic claim (`micro-averaged` over all retained claims across queries, vs. `macro-averaged` mean of per-query claim rates over non-abstained queries with $\ge 1$ retained claim).
- **Citation-level:** Computed over emitted `CitationReference` objects.
- **Evidence-level:** Computed over retrieved chunks/pages vs. gold `supporting_evidence`.

---

## 2. Retrieval Metrics *(Evidence-Level)*
- **Evidence Recall@k ($k \in \{1, 3, 5\}$):** Computed **only** over questions with $\ge 1$ gold `supporting_evidence` item (`unanswerable` questions with 0 gold items are excluded / `None`). Mean across answerable queries of $\frac{|\text{GoldPages}_q \cap \text{TopKPages}_q|}{|\text{GoldPages}_q|}$.
- **Mean Reciprocal Rank (MRR):** Mean across answerable queries of $\frac{1}{\text{rank}_q}$ (or `0.0` if no gold evidence appears in top-$k$).
- **Retrieval Latency (`retrieval_ms`):** Mean per-query retrieval + fusion wall-clock time (ms).

---

## 3. Answer Quality Metrics *(Question-Level & Claim-Level)*
- **Unconditional Answer Correctness:** $\frac{\text{\# queries where system output matches gold behavior}}{\text{total queries}}$ (for answerable: non-abstained and matches `reference_answer` + `required_answer_components` within `numerical_tolerance`; for unanswerable: `abstained == True`).
- **Conditional Answer Correctness:** $\frac{\text{\# correct non-abstained answers}}{\text{\# non-abstained answers}}$ (`None` if 0 non-abstained).
- **Answer Completeness:** Mean `answer_completeness` $\in [0, 1]$ across non-abstained answerable queries (`None` if 0).
- **Partial Answer Rate:** Fraction of non-abstained answerable queries that are partially complete ($0 < \text{completeness} < 1$).
- **Micro Supported-Claim Precision:** $\frac{\sum_q \text{supported\_claims}_q}{\sum_q \text{retained\_claims}_q}$ (`None` if 0 retained claims). **Abstained answers (0 retained claims) are never assigned `1.0` precision.**
- **Macro Supported-Claim Precision:** Mean of $\frac{\text{supported\_claims}_q}{\text{retained\_claims}_q}$ over queries with $\text{retained\_claims}_q > 0$ (`None` if no query has retained claims).
- **Micro / Macro Unsupported-Claim Rate:** $1 - \text{Supported-Claim Precision}$ at micro and macro levels respectively.

---

## 4. Citation Quality Metrics *(Citation-Level, Distinct from Semantic Support)*
- **Citation-Reference Validity:** $\frac{\sum_q \text{valid\_citations}_q}{\sum_q \text{total\_citations}_q}$ (`None` if 0 citations). Measures deterministic ID/span resolution only.
- **Semantic Citation Support:** Micro-averaged fraction of retained claims actually entailed by their cited `original_text` per **independent ground truth**. *(Valid reference $\neq$ semantic support.)*
- **Citation Coverage:** Fraction of retained claims carrying $\ge 1$ valid citation (`None` if 0 retained claims).
- **Duplicate Evidence Reference Rate:** Fraction of citations in a query referencing a previously cited `evidence_id` within the same claim/answer (`None` if 0 citations).
- **Page-Level Evidence Accuracy:** Mean across non-abstained answerable queries of whether cited `page_number`s match gold `supporting_evidence` pages.

---

## 5. Verification Metrics *(Claim-Level NLI Evaluation)*
- **3-Class Confusion Matrix (`supported`, `contradicted`, `insufficient`), Accuracy, Per-Class Precision/Recall/F1, Macro F1.**
- **False Acceptance Rate:** $\frac{\text{non-supported gold claims predicted supported}}{\text{total non-supported gold claims}}$.
- **False Rejection Rate:** $\frac{\text{supported gold claims predicted contradicted or insufficient}}{\text{total supported gold claims}}$.

---

## 6. Abstention Metrics *(Question-Level)*
- **Unanswerable Correct Abstention Rate (Abstention Recall):** $\frac{\text{abstained on unanswerable}}{\text{total unanswerable}}$ (`None` if 0 unanswerable).
- **Unanswerable Unsupported Answering Rate:** $\frac{\text{non-abstained on unanswerable}}{\text{total unanswerable}} = 1 - \text{Abstention Recall}$.
- **Abstention Precision:** $\frac{\text{abstained on unanswerable}}{\text{total abstained}}$ (`None` if 0 abstained).
- **False Abstention Rate:** $\frac{\text{abstained on answerable}}{\text{total answerable}}$ (`None` if 0 answerable).
- **Answer Coverage:** $\frac{\text{non-abstained queries}}{\text{total queries}}$.
- **Selective Risk:** $\frac{\text{incorrect non-abstained answers}}{\text{non-abstained answers}}$ (`None` if 0 non-abstained).

---

## 7. Performance & Exploratory Recovery Metrics
- **Performance:** Cold vs. warm latency, `retrieval_ms`, `generation_ms`, `verification_ms`, `recovery_ms`, `total_ms`, peak RAM (MiB), peak VRAM (MiB).
- **Recovery (Exploratory Group E):**
  - `recovery_attempt_rate` = $\frac{\text{attempted}}{\text{total}}$
  - `recovery_success_rate` = $\frac{\text{recovered AND independent ground-truth correct}}{\text{attempted}}$ (`None` if 0 attempted). *Verifier acceptance alone does not count as recovery success.*
  - `recovery_induced_false_acceptance` = $\frac{\text{attempted AND recovered to incorrect/unsupported answer}}{\text{attempted}}$ (`None` if 0 attempted).
