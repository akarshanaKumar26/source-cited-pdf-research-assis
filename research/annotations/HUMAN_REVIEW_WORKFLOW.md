# P7-R3-F Human Review Workflow, Transfer & Statistical Audit

**Benchmark Version:** `provisional_v0.1.0` (`frozen=False`)  
**Canonical Bundle SHA-256:** `8c8e639b0eaaa272279228a30b01a0d097ad3af3a4cf557a581651b736712192`  
**Backup Location (Git-ignored):** `research/datasets/backups/provisional_v0.1.0/`  
**Human Reviews Completed:** `0` (all `200` ordinary + `25` adversarial remain `provisional_ai`).

---

## 1. Primary Human Review (Member 1)
- **Artifacts (Git-ignored):**
  - `research/datasets/review_packages/member1_primary_review_v0.1.0/primary_ordinary_review.csv` (`200` items)
  - `research/datasets/review_packages/member1_primary_review_v0.1.0/primary_adversarial_review.csv` (`25` items)
- **Procedure:**
  1. Open each PDF locally from `research/datasets/pdfs/<document_id>.pdf` (or `research/datasets/adversarial_pdfs/<scenario_id>.pdf`) at the listed physical `page_numbers`.
  2. Fill `reviewer_id`, `review_decision` (`accept`, `correct`, `reject`, or `needs_further_evidence_inspection`), `corrected_reference_answer` (if `correct`), and `reviewer_notes`.
  3. Import locally via `import_primary_review_csv(bundle, csv_path)` (`research/annotations/review_workflow.py`), which rejects missing/AI `reviewer_id`s and preserves original annotations without auto-approving.

---

## 2. Blinded Independent Review (Member 2) & Local Transfer
- **Artifacts (Git-ignored):**
  - `research/datasets/review_packages/member2_blinded_review_v0.1.0/blinded_ordinary_review.csv` (`46` stratified ordinary items = `23.0%`; primary answers, claims, answerability, evidence, and status are **stripped**).
  - `research/datasets/review_packages/member2_blinded_review_v0.1.0/blinded_adversarial_review.csv` (`25` adversarial items; primary expected answers and status **stripped**).
- **Transfer & Source Reconstruction (No Cloud Upload / No Git Commit):**
  1. Member 2 reconstructs the 30 public-domain / `CC-BY-4.0` corpus PDFs locally via `tests\.venv\Scripts\python.exe -m research.corpus.build_local_corpus` (or receives an offline local copy of the 30 permitted US-Gov-PD / `CC-BY-4.0` PDFs + 25 derivative adversarial PDFs).
  2. Member 2 completes `reviewer_id` and independent judgment columns offline, returning the CSV locally to Member 1.
  3. After both reviews are recorded, run `compare_independent_review(bundle, member2_csv_path)` for comparison and adjudication.

---

## 3. Estimated Human Review Workload *(Estimates, Not Measured Times)*
- **Member 1 Primary Review (200 ordinary + 25 adversarial):** Estimated **~16–22 hours** across 5 batches (`~40` ordinary + `5` adversarial per batch: factual/paraphrase ~3–4 min/item; numerical/unit/multi-page/multi-doc ~5–8 min/item; unanswerable scope check ~5–7 min/item; adversarial ~3–4 min/item).
- **Member 2 Blinded Independent Review (46 ordinary + 25 adversarial):** Estimated **~4–6 hours** across 2 batches (`~23` ordinary + `12–13` adversarial per batch).

---

## 4. Cluster-Size Distribution & Statistical Limitations
- **`compute_question_clusters()`** clusters strictly on `AnnotationRecord.document_ids` (relevant evidence docs, **not** distractor docs in `AuthorizedScopeRecord`).
- **Held-out (`160` questions, `24` docs, `16` clusters):** Cluster sizes `[27, 20, 18, 18, 18, 12, 11, 8, 6, 5, 4, 4, 4, 3, 1, 1]` (largest=`27`, median=`7.0`).
- **Implications:** `16` clusters with unequal sizes (`1` to `27`) increases variance in document-clustered bootstrap CIs and gives top clusters (`27`, `20`, `18`) higher influence. Planned evaluation will report document-clustered bootstrap 95% CIs alongside **leave-one-cluster-out sensitivity analysis**.
