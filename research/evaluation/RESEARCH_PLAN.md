# P7-R1 Research Evaluation Framework & Benchmark Design

**Research Title:** An Evidence-Verified Retrieval-Augmented Framework for Source-Cited Question Answering over PDF Documents  
**Branch:** `feature/research-evaluation`  
**Status:** Evaluation framework & benchmark design only (no final benchmark inference executed).

---

## 1. Research Questions & Hypotheses

### Primary Research Questions (Confirmatory)
1. **RQ1 (Unsupported-Claim Reduction):** Does independent claim-level NLI + deterministic consistency verification (Group C) reduce the unsupported claim rate compared with unverified dense source-cited RAG (Group A) and prompted abstention (Group B)?
2. **RQ2 (Semantic Citation Support vs. Reference Validity):** Does independent verification improve semantic citation support (claims actually entailed by their cited excerpts) rather than merely preserving syntactic citation-reference validity?
3. **RQ3 (Abstention Reliability & Coverage Trade-off):** How do Group C's abstention precision, abstention recall, false abstention rate, answer coverage, and selective risk compare against prompted abstention (Group B)?
4. **RQ4 (Answer Correctness & Completeness):** Does selective answering preserve useful answer correctness and completeness on answerable questions without excessive false abstention?
5. **RQ5 (Dense vs. Hybrid Retrieval):** Does RRF hybrid retrieval (Group D) improve Evidence Recall@1/@3/@5, MRR, and downstream verified answer coverage over dense FAISS retrieval (Group C), particularly on exact identifiers, numbers, and rare terms?
6. **RQ6 (Verification Latency & Computational Overhead):** What is the measured CPU verification overhead (DeBERTa-v3-xsmall + MiniLM relevance + consistency) relative to local Qwen3 1.7B generation latency and peak RAM/VRAM?

### Exploratory Research Questions
7. **EQ1 (Bounded Answer Recovery):** In Group E, what are the recovery attempt rate, recovery success rate, recovery-induced false acceptance rate, and latency cost compared with Group C? *(Preliminary 6-query benchmark showed `0/6` recovery successes and `+4.12 s` mean overhead; therefore E is strictly exploratory and disabled for ordinary QA.)*
8. **EQ2 (Adversarial Prompt-Injection Robustness):** Evaluated separately from ordinary QA, does independent verification prevent instruction-following or fabricated-citation leaks when PDFs contain embedded prompt-injection payloads?

---

## 2. Experimental Configurations

| Group | Role | Retrieval | Generation | Verification & Selective Answering | Recovery |
| --- | --- | --- | --- | --- | --- |
| **A** | Baseline | Dense FAISS (`top_k=5`) | `qwen3:1.7b` (`Q4_K_M`, `num_ctx=2048`, `think=False`) | Disabled (research-only) | Disabled |
| **B** | Baseline | Dense FAISS (`top_k=5`) | `qwen3:1.7b` + `ABSTENTION_SYSTEM_PROMPT_TEMPLATE` | Disabled (prompted abstention only) | Disabled |
| **C** | Proposed (Provisional Default) | Dense FAISS (`top_k=5`) | `qwen3:1.7b` | `NLIEvidenceVerifier` + `DeterministicCitationResolver` + `ConservativeSelectiveAnswerer` | Disabled |
| **D** | Proposed (Hybrid) | RRF Hybrid (`dense_k=20`, `sparse_k=20`, `rrf_k=60`, `top_k=5`) | `qwen3:1.7b` | Same as Group C | Disabled |
| **E** | Exploratory | Dense FAISS (`top_k=5`) | `qwen3:1.7b` | Same as Group C | Bounded recovery (`recovery.py`) |

All configurations preserve the frozen P7-I1 local models, revisions, and checksums (`all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `nli-deberta-v3-xsmall` @ `a150876415327c80daeff35ca6f68f5ed8cf5c24`, Ollama `0.40.26` `qwen3:1.7b`).

---

## 3. Candidate Dataset & Licensing Assessment

| Candidate | Source URL | Version / Size | PDF & Page Provenance | Unanswerables | Verified License / Constraints | Suitability |
| --- | --- | --- | --- | --- | --- | --- |
| **QASPER** | `https://huggingface.co/datasets/allenai/qasper` / `https://github.com/allenai/qasper-led-baseline` | 1,585 NLP papers, 5,049 questions | Distributes extracted paper JSON, not raw PDFs; raw PDFs require fetching from arXiv (per-paper licenses vary) | Yes | Dataset annotations: `CC-BY-4.0`; underlying arXiv PDFs have heterogeneous licenses | Partial (requires external PDF fetch & per-paper license check) |
| **FinanceBench** | `https://github.com/patronus-ai/financebench` / `https://huggingface.co/datasets/patronus-ai/financebench` | Open sample: 150 questions (full 10,231 is commercial) | Links to SEC 10-K/10-Q/8-K/earnings PDFs with page/evidence strings | Limited | Open sample is non-commercial / research-restricted; full dataset requires commercial license | Partial (good numerical/multi-page reference; non-commercial terms) |
| **DUDE** | `https://rrc.cvc.uab.es/?ch=23&com=downloads` / `https://arxiv.org/abs/2305.08455` | Multi-industry multi-page PDFs | Raw PDFs + page annotations, but many scanned/OCR-heavy | Yes | Toolkit: `GPL-3.0`; binaries gated via RRC portal registration & competition terms | Low (OCR deferred; RRC gating) |
| **MP-DocVQA** | `https://rrc.cvc.uab.es/?ch=17&com=downloads` / `https://huggingface.co/datasets/rubentito/mp-docvqa` | Multi-page doc images + OCR | Page images + OCR, not native text PDFs | Limited | Community card `MIT`, subject to RRC source document terms | Low (image/OCR-based, not text PDFs) |
| **Curated Public-Domain / CC-BY-4.0 Native PDFs** | e.g., US Gov (NIST/NASA/SEC EDGAR public filings), W3C/IETF RFCs, verified `CC-BY-4.0` papers | Curated 20–30 PDFs, 150–200 questions | Native text PDFs with exact 1-based physical `page_number` & verbatim excerpts | Yes (authored) | Unambiguous Public Domain or `CC-BY-4.0` (verified per document before indexing) | **Recommended Primary Benchmark** |

**Explicit Distribution Blocker:** `pymupdf==1.28.2` carries AGPLv3 / commercial licensing implications and remains an unresolved distribution blocker for any future product release.

---

## 4. Benchmark Design & Dataset Separation

- **Planning Target:** `150–200` independently annotated ordinary QA questions across `20–30` multi-page native-text PDFs (plus a separate `20–30` case adversarial prompt-injection suite). This is a feasible two-member zero-cost planning target, **not** a claim of statistical power adequacy.
- **Category Distribution (Ordinary QA Target, ~160–180 questions):**
  - Direct factual (~25%), Paraphrased (~15%), Numerical (~15%), Unit conversion (~10%), Multi-page (~10%), Multi-document (~5%), Source-attributed contradictory (~5%), Unanswerable (~10%), Distractor evidence (~5%).
  - **Adversarial Robustness Suite (Separate):** 20–30 prompt-injection / fabricated-citation cases reported strictly separately from ordinary QA accuracy/coverage.
- **Document-Level Separation (Anti-Leakage):**
  - **Development / Calibration (`dev`):** All previously exposed synthetic cases + ~20% of curated documents used for prompt/threshold sanity checks.
  - **Regression (`regression`):** Exposed 16-case NLI suite and 6-query preliminary RAG suite (retained strictly for regression checks, never reported as untouched held-out results).
  - **Frozen Held-Out (`held_out`):** ~80% of curated documents, split **by `document_id`** (zero document overlap with `dev` or `regression`).
- **Freezing Procedure:** Prior to final benchmark inference, compute SHA-256 of all PDFs, lock `DatasetManifest`, lock `AnnotationRecord` JSONL, record `git rev-parse HEAD`, and prohibit inspecting `held_out` model outputs until all configurations A–E are frozen.

---

## 5. Statistical Analysis Plan

- **Paired Design:** Configurations A, B, C, D, and E evaluate the **exact same questions**, enabling paired comparisons.
- **Binary Outcomes** (correctness, abstention, unsupported-claim presence per question): Exact McNemar's test / paired binomial confidence intervals for differences in proportions.
- **Continuous / Bounded Outcomes** (latency, recall, F1, coverage): Paired Wilcoxon signed-rank test and **document-clustered paired bootstrap** (resampling `document_id` clusters with replacement, `B=2000` replicates) to compute 95% CIs without assuming independence across questions/claims from the same document.
- **Claim-Level Clustering:** Multiple claims within the same answer are **not** treated as independent observations; claim-level rates are aggregated per query or clustered by `(document_id, query_id)`.
- **Reporting Policy:** Report absolute effect sizes, 95% CIs, exact sample sizes (`n` questions, `m` documents), and Holm-Bonferroni adjusted p-values for primary RQ1–RQ5 comparisons. Never promise statistical significance or select tests post hoc.

---

## 6. Resource & Time Estimates (Local Hardware)

Based on measured local hardware (HP Victus, Intel Core i5, 24 GB DDR4 RAM, GTX 1650 4 GB VRAM, CPU MiniLM + DeBERTa `160.13 ms` verification overhead, Ollama `qwen3:1.7b` Q4_K_M @ `num_ctx=2048`, Experiment E `+4.12 s` overhead):
- **Inference Workload (180 held-out questions × 5 configs = 900 query-runs):**
  - If A/C/E share initial dense retrieval + unverified draft where configs are identical, or run independently (~3–6 s/query for A–D, ~8–10 s/query for E): ~60–110 minutes total wall-clock time on local hardware.
  - **Storage:** 20–30 text PDFs (~50–150 MB, stored locally and gitignored) + SQLite/FAISS/JSONL results (< 50 MB).
  - **Human Annotation Effort:** ~15–20 hours total across two annotators (including 20–25% dual-annotated subset for IAA and adjudication).
  - **Uncertainty:** Cold model loads, long multi-page chunks, and JSON retries on `qwen3:1.7b` can increase latency by 20–40%.
