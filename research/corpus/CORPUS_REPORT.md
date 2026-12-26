# P7-R2-F Corpus Selection, Expansion & Final Eligibility Report

**Branch:** `feature/research-corpus`  
**Local Manifest (Git-ignored):** `research/datasets/corpus_manifest.json` (`sha256`: `9b52086263b6b806cafe607f4c911de9752b1d3b10695e3eba573d7459821403`)  
**Synthetic Example (Tracked):** `research/corpus/corpus_manifest.example.json`  
**Status:** Expanded, licensing-audited, near-duplicate-audited, and provisionally split (`30` eligible PDFs across `30` document families and `27` independent clusters). No benchmark questions or model inference executed.

---

## 1. Corpus Summary Statistics (Observed)
- **Candidates Investigated:** `37` (`29` initial + `8` P7-R2-F expansion candidates)
- **Final Eligible Documents:** `30` (`30` distinct `document_family_id`s, `27` independent clusters)
- **Excluded Candidates:** `7` (`3` USGS PDFs > 25 MiB cap; `2` CBO PDFs returning `HTTP 403`; `1` formally retracted PLOS article; `1` FinanceBench restrictive non-commercial sample)
- **Total Downloaded Storage (Eligible):** `75,729,316` bytes (~`72.22 MiB` / `75.73 MB`)
- **Total Pages / Usable Text Pages:** `1,189` total / `1,188` usable (`0` suspected scanned pages)
- **Language Distribution:** `en`: `30` (100%)
- **Publishers:** `PLOS` (12), `NIST` (8), `GAO` (4), `NASA NTRS` (4), `USGS` (2)
- **Domains (10):** `cybersecurity` (6), `energy_engineering` (5), `public_health` (4), `earth_environmental` (4), `ai_governance` (2), `aviation_cybersecurity` (2), `institutional_policy` (2), `agriculture` (2), `demographics` (2), `measurement_metrology` (1)
- **Provisional Splits (`seed=42`, prior 24 assignments preserved):**
  - `dev`: `6` documents (`5` independent clusters)
  - `held_out`: `24` documents (`22` independent clusters, exceeding the `>= 20` target)

---

## 2. Individual Licensing, Presentation PDF & Near-Duplicate Audits
- **Individual Licensing Audit:**
  - **NIST (8):** U.S. Government works under 17 U.S.C. § 105 (`nist.gov/open/copyright...`); no third-party copyright notices found in first-page inspections.
  - **GAO (4) & USGS (2):** U.S. Government public domain (`gao.gov/about/policies/copyright`, `usgs.gov/.../copyrights-and-credits`); `usgs_fs_2026_3032` explicitly carries a public-domain notice.
  - **NASA NTRS (4):** U.S. Government / NASA STI publications; `nasa_20205006303` includes a USRA co-author with no separate third-party copyright restriction.
  - **PLOS (12):** Each article carries an explicit `CC-BY-4.0` open-access license notice on page 1.
  - **Unresolved licensing issues:** `0` among the 30 accepted PDFs (2 CBO PDFs were excluded on `HTTP 403`; FinanceBench remains excluded under current selection policy without generalizing to all non-commercial research).
- **Presentation PDF (`nasa_20205006303`) Decision:** **Retained with category restriction.** Pages 3–25 contain complete prose paragraphs (e.g., 1,553–1,773 chars/page on P3–P4); spaced-header slides (P1–P2) and figure-only diagrams are excluded from question authoring.
- **Near-Duplicate Heuristic Audit (`detect_near_duplicates`):** Checked normalized title token Jaccard (`threshold=0.75`) and 5-gram word-shingle Jaccard (`threshold=0.40`) across all 30 eligible PDFs: **0 pairs flagged** (`[]`). *(Heuristic only, not definitive proof of non-duplication.)*

---

## 3. Provisional Evidence-Capacity Matrix *(No Questions Authored Yet)*

| Category | Target | Eligible Sources & Sections / Page Ranges | Est. Distinct Opportunities | Notes / Restrictions |
| --- | --- | --- | --- | --- |
| `direct_factual` | 40 | All 30 docs (e.g., `nist_ai_100_1` P1–48, `nist_sp_800_207` P1–59, `gao_21_86` P1–55, PLOS articles) | 120+ | Abundant across `dev` and `held_out`. |
| `paraphrased` | 30 | `nist_ai_100_1`, `gao_16_122`, `plos_pwat_0000516`, `plos_pclm_0000370`, `plos_pone_0355679` | 65+ | Sufficient across both splits. |
| `numerical` | 30 | `nist_sp_330_2019` (P1–138), `usgs_sir_2026_5086` (P10–55), `nasa_20180000927`, `plos_pone_0296418`, `plos_pone_0300124` | 75+ | Verified extractable numbers & tables. |
| `unit_conversion` | 20 | `nist_sp_330_2019` (SI prefixes/units P15–60), `nasa_20180000927`, `nasa_20230009302`, `usgs_sir_2026_5086`, `plos_pone_0122310` | 35+ | Values + units co-extracted in text. |
| `multi_page` | 20 | `nist_sp_800_171r2` (P1–114), `gao_26_107693` (P1–84), `nist_sp_800_63_3` (P1–76), `plos_pmed_1002599` | 45+ | Requires cross-page synthesis. |
| `multi_document` | 10 | `grp_fips_security` (`dev`: FIPS 199+200), `grp_gao_aviation` (`held_out`: GAO-21-86 + GAO-26-107693), `grp_climate_warming` (`held_out`: PLOS 0081648 + 1002804) | 15–20 | Kept strictly within single splits. |
| `contradictory_sources` | 10 | `plos_pclm_0000370` (attributed opposing claims), `grp_gao_aviation` (2020 vs 2026 findings), `grp_climate_warming` (1.5°C vs 2.0°C policy targets) | 12–15 | Tightest category; requires comparable subjects/conditions. |
| `unanswerable` | 40 | All 30 docs (`dev` + `held_out`) via out-of-scope / absent-metric / plausible-distractor queries | 60+ | Must be validated against authorized scope during annotation. |

---

## 4. Reproducibility & Reconstruction
- **Command:** `tests\.venv\Scripts\python.exe -m research.corpus.build_local_corpus`
- **Guarantees:** Deterministic `seed=42`, TLS-verified HTTPS downloads, atomic `.tmp` writes, `%PDF-` signature validation, SHA-256 verification, idempotent caching, and `changed_upstream` rejection without silent replacement.
- **Manifest vs. Corpus Identity:** `corpus_manifest.json` SHA-256 (`9b52086263b6b806cafe607f4c911de9752b1d3b10695e3eba573d7459821403`) verifies local manifest integrity; reproducible corpus identity is anchored by the 30 raw PDF SHA-256s and `normalized_content_sha256`s.
- **Blockers:** `pymupdf==1.28.2` AGPLv3/commercial licensing remains an unresolved application distribution blocker; `worker/tests` CI coverage remains deferred shared CI maintenance.
