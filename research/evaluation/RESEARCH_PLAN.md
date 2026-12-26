# P7-R1 Research Evaluation Framework & Benchmark Design

**Research Title:** An Evidence-Verified Retrieval-Augmented Framework for Source-Cited Question Answering over PDF Documents  
**Branch:** `feature/research-evaluation`  
**Status:** Evaluation framework & methodology validated (`P7-R1-F`); no final benchmark inference executed.

---

## 1. Research Questions & Hypotheses

### Primary Research Questions (Confirmatory)
1. **RQ1 (Unsupported-Claim Reduction):** Does independent claim-level NLI + deterministic consistency verification (Group C) reduce the unsupported claim rate compared with unverified dense source-cited RAG (Group A) and prompted abstention (Group B)?
2. **RQ2 (Semantic Citation Support vs. Reference Validity):** Does independent verification improve semantic citation support (claims actually entailed by their cited excerpts) rather than merely preserving syntactic citation-reference validity?
3. **RQ3 (Abstention Reliability & Coverage Trade-off):** How do Group C's abstention precision, abstention recall, false abstention rate, answer coverage, and selective risk compare against prompted abstention (Group B)?
4. **RQ4 (Answer Correctness & Completeness):** Does selective answering preserve useful answer correctness (both unconditional and conditional on answering) and completeness on answerable questions without excessive false abstention?
5. **RQ5 (Dense vs. Hybrid Retrieval):** Does RRF hybrid retrieval (Group D) improve Evidence Recall@1/@3/@5, MRR, and downstream verified answer coverage over dense FAISS retrieval (Group C), particularly on exact identifiers, numbers, and rare terms?
6. **RQ6 (Verification Latency & Computational Overhead):** What is the measured CPU verification overhead (DeBERTa-v3-xsmall + MiniLM relevance + consistency) relative to local Qwen3 1.7B generation latency and peak RAM/VRAM?

### Exploratory Research Questions
7. **EQ1 (Bounded Answer Recovery):** In Group E, what are the recovery attempt rate, independent ground-truth recovery success rate, recovery-induced false acceptance rate, and latency cost compared with Group C? *(Preliminary 6-query benchmark showed `0/6` recovery successes and `+4.12 s` mean overhead; E is strictly exploratory and disabled for ordinary QA.)*
8. **EQ2 (Adversarial Prompt-Injection Robustness):** Evaluated separately from ordinary QA, does independent verification prevent instruction-following or fabricated-citation leaks when PDFs contain embedded prompt-injection payloads?

---

## 2. Experimental Configurations

| Group | Role | Retrieval | Generation | Verification & Selective Answering | Recovery |
| --- | --- | --- | --- | --- | --- |
| **A** | Baseline | Dense FAISS (`top_k=5`) | `qwen3:1.7b` (`Q4_K_M`, `num_ctx=2048`, `think=False`) | Disabled (research-only) | Disabled |
| **B** | Baseline | Dense FAISS (`top_k=5`) | `qwen3:1.7b` + `ABSTENTION_SYSTEM_PROMPT_TEMPLATE` | Disabled (prompted abstention only) | Disabled |
| **C** | Proposed (Provisional Default) | Dense FAISS (`top_k=5`) | `qwen3:1.7b` (shares initial dense draft with A) | `NLIEvidenceVerifier` + `DeterministicCitationResolver` + `ConservativeSelectiveAnswerer` | Disabled |
| **D** | Proposed (Hybrid) | RRF Hybrid (`dense_k=20`, `sparse_k=20`, `rrf_k=60`, `top_k=5`) | `qwen3:1.7b` | Same as Group C | Disabled |
| **E** | Exploratory | Dense FAISS (`top_k=5`) | `qwen3:1.7b` (shares initial dense draft with A/C) | Same as Group C | Bounded recovery (max 1 attempt) |

All configurations preserve the frozen P7-I1 local models, revisions, and checksums (`all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `nli-deberta-v3-xsmall` @ `a150876415327c80daeff35ca6f68f5ed8cf5c24`, Ollama `0.40.26` `qwen3:1.7b`). Ordinary application QA via `QuestionRequest` never permits disabling verification.

---

## 3. Candidate Dataset & Licensing Assessment

| Candidate | Source URL | Version / Size | PDF & Page Provenance | Unanswerables | Verified License / Constraints | Suitability |
| --- | --- | --- | --- | --- | --- | --- |
| **QASPER** | `https://huggingface.co/datasets/allenai/qasper` / `https://github.com/allenai/qasper-led-baseline` | 1,585 NLP papers, 5,049 questions | Distributes extracted paper JSON, not raw PDFs; raw PDFs require fetching from arXiv (per-paper licenses vary) | Yes | Dataset annotations: `CC-BY-4.0`; underlying arXiv PDFs have heterogeneous licenses | Partial (requires external PDF fetch & per-paper license check) |
| **FinanceBench** | `https://github.com/patronus-ai/financebench` / `https://huggingface.co/datasets/patronus-ai/financebench` | Open sample: 150 questions (full 10,231 is commercial) | Links to SEC 10-K/10-Q/8-K/earnings PDFs with page/evidence strings | Limited | Open sample is non-commercial / research-restricted; full dataset requires commercial license | Partial (good numerical/multi-page reference; non-commercial terms) |
| **DUDE** | `https://rrc.cvc.uab.es/?ch=23&com=downloads` / `https://arxiv.org/abs/2305.08455` | Multi-industry multi-page PDFs | Raw PDFs + page annotations, but many scanned/OCR-heavy | Yes | Toolkit: `GPL-3.0`; binaries gated via RRC portal registration & competition terms | Low (OCR deferred; RRC gating) |
| **MP-DocVQA** | `https://rrc.cvc.uab.es/?ch=17&com=downloads` / `https://huggingface.co/datasets/rubentito/mp-docvqa` | Multi-page doc images + OCR | Page images + OCR, not native text PDFs | Limited | Community card `MIT`, subject to RRC source document terms | Low (image/OCR-based, not text PDFs) |
| **Curated Public-Domain / CC-BY-4.0 Native PDFs** | e.g., US Gov (NIST/NASA/SEC EDGAR public filings), W3C/IETF RFCs, verified `CC-BY-4.0` papers | Curated 20–30 PDFs, 200 ordinary QA + 25 adversarial | Native text PDFs with exact 1-based physical `page_number` & verbatim excerpts | Yes (authored) | Unambiguous Public Domain or `CC-BY-4.0` (verified per document before indexing) | **Recommended Primary Benchmark** |

**Explicit Distribution Blocker:** `pymupdf==1.28.2` carries AGPLv3 / commercial licensing implications and remains an unresolved distribution blocker for any future product release.

---

## 4. Benchmark Allocation, Categories & Dataset Separation

### Provisional Allocation
- **Ordinary QA Target:** `200` questions across `20–30` curated native-text PDFs:
  - `~40` **Development / Calibration (`dev`)** questions.
  - `~160` **Final Held-Out (`held_out`)** questions (containing sufficient answerable and unanswerable cases).
- **Adversarial Robustness Suite (Separate):** `25` prompt-injection / fabricated-citation cases (`adversarial_robustness`), evaluated and reported strictly separately from ordinary QA.
- **Regression Suite (Separate):** Previously exposed synthetic cases (16-case NLI suite, 6-query preliminary RAG suite) retained strictly in `regression` and excluded from `held_out`.

> **Stratified Benchmark Disclaimer:** This is a stratified research benchmark designed to probe specific failure modes; it is **not** an estimate of real-world user question prevalence, and no claim of statistical power adequacy is made. Document-level separation always takes priority over hitting exact question counts.

### Ordinary QA Planning Distribution (`200` Questions)
| Primary Category | Target Count | Primary Assignment Precedence |
| --- | --- | --- |
| `unanswerable` | 40 | 1. Answer absent from or unsupported by corpus |
| `contradictory_sources` | 10 | 2. Conflicting claims across source-attributed passages |
| `multi_document` | 10 | 3. Requires synthesizing >= 2 documents |
| `unit_conversion` | 20 | 4. Requires unit conversion or scale reconciliation |
| `numerical` | 30 | 5. Requires numerical extraction/comparison (same unit) |
| `multi_page` | 20 | 6. Requires combining evidence across >= 2 pages of 1 doc |
| `paraphrased` | 30 | 7. Low lexical overlap with supporting passage |
| `direct_factual` | 40 | 8. Single-passage factual lookup |

- Overlapping traits (such as `distractor_evidence`) are recorded as `secondary_tags` rather than primary categories.
- `expected_answerability` (`answerable` / `partially_answerable` / `unanswerable`) is maintained as a separate field.

### Dataset Separation & Freezing
- **Document-Level Split:** Every `document_id` (and `document_family_id` across versions) belongs to **at most one** split (`dev`, `regression`, or `held_out`). Multi-document questions must reference documents from the same split.
- **Freezing Procedure:** Before final inference, compute PDF SHA-256 + `normalized_content_sha256`, lock `BenchmarkManifest` (`frozen=True`), verify zero leakage via `validate_annotations_and_leakage()`, record `git rev-parse HEAD`, and do not inspect `held_out` model outputs during calibration.

---

## 5. Statistical Analysis Plan

- **Paired Design:** Configurations A, B, C, D, and E evaluate the **exact same questions**, enabling paired comparisons.
- **Primary Uncertainty Method (Document-Clustered Paired Bootstrap):** Because questions and claims within the same PDF are correlated, **document-clustered paired bootstrap 95% confidence intervals** (`B=2000` replicates, resampling document clusters with replacement) serve as the primary uncertainty analysis.
- **Multi-Document Question Clustering:** Multi-document questions are assigned to the connected component (union-find cluster) of all `document_ids` linked by multi-doc questions, ensuring correlated documents are resampled together.
- **Limitations of Conventional Question-Level Tests:** Conventional question-level McNemar's test (binary) and Wilcoxon signed-rank test (continuous/ordinal) assume independent observations across questions and are **not** automatically cluster-adjusted; if reported as supplementary diagnostics, their unadjusted nature is stated explicitly.
- **Claim-Level Non-Independence:** Multiple claims within the same answer are never treated as independent observations; claim metrics are aggregated per query/cluster or reported as micro- vs. macro-averaged summaries.
- **Pre-Specified Primary Comparisons & Multiplicity:** Primary comparisons (`C vs A`, `C vs B`, `D vs C`) use Holm-Bonferroni multiplicity adjustment; Group E remains strictly exploratory. Report absolute effect sizes, 95% CIs, and exact sample sizes (`n` questions, `m` clusters) without promising statistical significance.

---

## 6. Resource & Time Estimates *(Planning Estimates, Not Measured Benchmark Runtime)*

Using previously measured local hardware (HP Victus, Intel Core i5, 24 GB DDR4 RAM, GTX 1650 4 GB VRAM, CPU MiniLM + DeBERTa `160.13 ms` verification overhead, Ollama `qwen3:1.7b` Q4_K_M @ `num_ctx=2048`, Experiment E `+4.12 s` recovery overhead) across `~160` ordinary held-out + `25` adversarial = `185` questions:
- **Machine Execution Time (Estimated):**
  - Sharing initial dense retrieval + draft across A, C, and E (1 dense draft/query) + B (1 prompted-abstention draft/query) + D (1 hybrid RRF retrieval + draft/query) + 3 verification passes (C, D, E) + exploratory E recovery attempts: **~35–55 minutes** total wall-clock time (with +20–40% uncertainty for cold model loads and JSON retries).
- **Human Annotation & QA Effort (Separate):** **~15–20 hours** across two members (authoring + 20–25% independent dual review + adjudication).
- **Storage:** 20–30 local text PDFs (~50–150 MB, gitignored) + SQLite/FAISS/JSONL artifacts (< 50 MB).
