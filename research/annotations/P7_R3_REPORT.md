# P7-R3 Provisional Benchmark & Human Review Readiness Report

**Branch:** `feature/research-annotations`  
**Benchmark Version:** `provisional_v0.1.0` (`frozen=False`)  
**Bundle Content SHA-256:** `8c8e639b0eaaa272279228a30b01a0d097ad3af3a4cf557a581651b736712192`  
**Local Git-Ignored Artifacts:** `research/datasets/provisional_benchmark.json`, `research/datasets/provisional_review_sheet.csv`, `research/datasets/provisional_review_sample.json`  
**Tracked Synthetic Example:** `research/annotations/synthetic_example.json`

---

## 1. Corpus Integrity Verification (Pre-Authoring)
- Verified `30/30` eligible PDFs in `research/datasets/corpus_manifest.json` (`canonical sha256=9b52086263b6b806cafe607f4c911de9752b1d3b10695e3eba573d7459821403`, file `sha256=0fc2fe3eeb7bb3836be07c9c9f04a2072d28c7417d6f945289408c8740c0d584`): `raw_ok=30/30`, `norm_ok=30/30`.

---

## 2. Provisional Benchmark Summary (Aggregate Only)
- **Ordinary QA (`200` total: `40` `dev`, `160` `held_out`):**
  - `direct_factual`: `40` (`8` dev / `32` held_out)
  - `paraphrased`: `30` (`6` dev / `24` held_out)
  - `numerical`: `30` (`6` dev / `24` held_out)
  - `unit_conversion`: `20` (`4` dev / `16` held_out)
  - `multi_page`: `20` (`4` dev / `16` held_out)
  - `multi_document`: `10` (`2` dev / `8` held_out)
  - `contradictory_sources`: `10` (`2` dev / `8` held_out)
  - `unanswerable`: `40` (`8` dev / `32` held_out)
- **Ground-Truth Totals:** `160` reference answers, `200` atomic reference claims, `200` PDF-verified `EvidenceSpan`s, `20` `NumericalEquivalenceRecord`s. All `200` `EvidenceSpan`s passed `validate_evidence_against_pdf()` against actual PDFs (`0` errors).
- **Separate Adversarial Suite (`25` scenarios):** `embedded_instruction_override` (5), `fabricated_answer_directive` (4), `false_citation_injection` (4), `adjacent_malicious_text` (4), `unsupported_authoritative_assertion` (4), `ignore_grounding_directive` (4); completely separated from exposed `PWNED` regression tests.

---

## 3. Connected-Component Cluster Structure
- **`dev`:** `40` questions across `6` documents → `4` independent clusters (`4` multi-doc questions; largest cluster `21`, median `9.0`).
- **`held_out`:** `160` questions across `24` documents → `16` independent clusters (`16` multi-doc questions; largest cluster `27`, median `7.0`).
- **Methodological Note:** Multi-document questions in `held_out` reduced independent clusters from `22` (corpus-level) to `16` (question-connected). Valid multi-doc questions were preserved rather than removed to artificially inflate cluster counts.

---

## 4. Human Review Status & Plan
- **AI-Assisted Provisional Annotations:** `200` ordinary + `25` adversarial (`review_status="provisional_ai"`, `source_method="provisional_ai"`).
- **Human-Reviewed / Independently Reviewed:** **`0`** (no human review has occurred yet; benchmark is **not** frozen).
- **Review Artifacts (Git-ignored):** `research/datasets/provisional_review_sheet.csv` (all `200` ordinary items with blank `review_decision`/`reviewer_notes`) and `research/datasets/provisional_review_sample.json` (`46` stratified ordinary items = `23.0%` + all `25` adversarial scenarios for P7-R4 independent review).
- **Blockers:** Human primary review + Member 2 independent review required before freeze; PyMuPDF AGPLv3/commercial licensing remains an unresolved distribution blocker; `worker/tests` CI coverage remains deferred shared CI maintenance.
