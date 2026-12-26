# Ground-Truth Annotation Guide & Quality Assurance Plan (P7-R1)

## 1. Core Principles
1. **Model Independence:** Ground truth MUST be authored independently of any LLM (`qwen3:1.7b`) or NLI verifier (`nli-deberta-v3-xsmall`) outputs. Never use NLI predictions as ground-truth labels.
2. **Provisional AI-Assisted Flag:** Any AI-assisted draft annotation MUST be marked `review_status = "provisional_ai"` and cannot enter `held_out` evaluation until independently verified and promoted to `"approved"` by a human annotator.
3. **No Fabricated Records:** Never fabricate human review records, timestamps, or agreement scores.
4. **Copyright & Privacy:** Never commit copyrighted PDFs or private user documents to Git (`research/datasets/*.pdf` remains gitignored).

---

## 2. Required Annotation Fields (`AnnotationRecord`)
Every evaluation question in `research/annotations/` must provide:
- `question_id`: Unique stable identifier (e.g., `q_held_001`).
- `split`: `"dev"`, `"regression"`, or `"held_out"`.
- `suite`: `"ordinary_qa"` or `"adversarial_robustness"`.
- `category`: One of `direct_factual`, `paraphrased`, `numerical`, `unit_conversion`, `multi_page`, `multi_document`, `contradictory_sources`, `unanswerable`, `distractor_evidence`, `prompt_injection`.
- `document_ids` & `document_versions`: List of authorized `(document_id, document_version)` pairs.
- `question_text`: Exact question string.
- `expected_answerability`: `"answerable"`, `"partially_answerable"`, or `"unanswerable"`.
- `expected_abstention`: `true` if the system should abstain, `false` otherwise.
- `reference_answer`: Concise gold reference answer (empty string if `unanswerable`).
- `atomic_reference_claims`: List of atomic factual propositions required for completeness.
- `required_answer_components`: Key entities/values/units that must appear for correctness.
- `supporting_evidence`: List of `{document_id, document_version, page_number (1-based), excerpt (verbatim from PDF)}` items.
- `contradictory_evidence`: List of conflicting `{document_id, document_version, page_number, excerpt}` items where applicable.
- `acceptable_variants`: Valid paraphrases or unit-equivalent forms.
- `numerical_tolerance`: Optional `{relative_tol, absolute_tol, unit}` where justified.
- `provenance`: `{author_id, source_method ("human" | "provisional_ai"), created_at_utc}`.
- `review_status`: `"draft"`, `"provisional_ai"`, `"reviewed"`, `"adjudicated"`, or `"approved"`.

---

## 3. Two-Member Quality Assurance (QA) Plan
1. **Primary Annotation:** Member 1 authors the initial `AnnotationRecord` set from the curated public-domain / `CC-BY-4.0` PDFs without interrupting Member 2's platform work.
2. **Independent Subset Review:** Once available, Member 2 independently labels a stratified **20–25% representative subset** (covering all categories, without seeing Member 1's labels) for `expected_answerability`, `expected_abstention`, and `supporting_evidence` page numbers.
3. **Disagreement Recording & IAA:** Record all disagreements in a structured log and compute **Cohen's kappa ($\kappa$)** on `expected_answerability` and `expected_abstention` (plus page-level Jaccard overlap on `supporting_evidence`).
4. **Adjudication & Exclusion Criteria:**
   - Both members review disagreements against the physical PDF pages.
   - **Exclude** any question whose wording is genuinely ambiguous, whose source text is corrupted/illegible, or where two reviewers cannot reach consensus after inspecting the PDF.
5. **Ground-Truth Versioning:** Freeze approved annotations under a versioned manifest (e.g., `benchmark_v1.0.0`) with SHA-256 checksums before running final held-out inference.
