# P7-R2 Corpus Selection, Acquisition & Validation Report

**Branch:** `feature/research-corpus`  
**Local Manifest (Git-ignored):** `research/datasets/corpus_manifest.json` (`sha256`: `af9b1f709cb8e42ae88211c38a82d573f0693d620679a33b8a12d57208cf0f7b`)  
**Synthetic Example (Tracked):** `research/corpus/corpus_manifest.example.json`  
**Status:** Corpus acquired, quality-assessed, and provisionally split (`24` eligible PDFs across `24` document families and `21` independent clusters). No benchmark questions or model inference executed.

---

## 1. Corpus Selection & Eligibility Protocol
- **Permitted Licenses Only:** U.S. Government Public Domain works (17 U.S.C. § 105: NIST, GAO, NASA NTRS, USGS) and Open-Access `CC-BY-4.0` peer-reviewed articles (PLOS).
- **Explicit Exclusions:** Restrictive/non-commercial datasets (e.g., FinanceBench open sample), formally retracted articles (`10.1371/journal.pone.0297529`), and files exceeding the 25 MiB (`26,214,400` bytes) acquisition cap (`3` USGS reports: 46.7 MB–182.2 MB).
- **Quality Gate (Read-Only Intelligence Integration):** Every acquired PDF is assessed via `PyMuPDFExtractor` + `DeterministicTextNormalizer` requiring `>= 50%` usable text pages, `>= 500` normalized characters, `<= 5%` garbled characters, and zero encryption.

---

## 2. Corpus Summary Statistics (Observed)
- **Candidates Investigated:** `29`
- **Successfully Acquired:** `24` (`5` excluded: `3` oversized USGS PDFs > 25 MiB, `1` retracted PLOS article, `1` FinanceBench restrictive license)
- **Final Eligible Documents:** `24` (`24` distinct `document_family_id`s, `21` independent clusters)
- **Total Downloaded Storage (Eligible):** `69,147,055` bytes (~`65.94 MiB` / `69.15 MB`)
- **Total Pages / Usable Text Pages:** `947` total / `946` usable (`0` suspected scanned pages)
- **Languages:** `en`: `24` (100%)
- **Publishers:** `NIST` (7), `PLOS` (7), `GAO` (4), `NASA NTRS` (4), `USGS` (2)
- **Domains:** `cybersecurity` (6), `energy_engineering` (5), `public_health` (4), `earth_environmental` (4), `ai_governance` (2), `aviation_cybersecurity` (2), `institutional_policy` (1)
- **Provisional Splits (`seed=42`, family/cluster-grouped):**
  - `dev`: `5` documents (`4` clusters: `grp_fips_security` [2], `nasa_20230009302`, `nasa_20230015788`, `plos_pclm_0000968`)
  - `held_out`: `19` documents (`17` independent clusters, including `grp_gao_aviation` [2] and `grp_climate_warming` [2])

---

## 3. Document Inventory & Licensing Register

| Document ID | Publisher | Year | Pages (Usable/Total) | Domain | License | Split | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `nist_ai_100_1` | NIST | 2023 | 48/48 | `ai_governance` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `nist_sp_800_207` | NIST | 2020 | 59/59 | `cybersecurity` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `nist_sp_800_88r1` | NIST | 2014 | 65/65 | `cybersecurity` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `nist_sp_800_171r2` | NIST | 2020 | 114/114 | `cybersecurity` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `nist_fips_199` | NIST | 2004 | 13/13 | `cybersecurity` | US-Gov-PD (17 USC 105) | `dev` | Eligible |
| `nist_fips_200` | NIST | 2006 | 17/17 | `cybersecurity` | US-Gov-PD (17 USC 105) | `dev` | Eligible |
| `nist_sp_800_63_3` | NIST | 2017 | 76/76 | `cybersecurity` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `gao_21_86` | GAO | 2020 | 55/55 | `aviation_cybersecurity` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `gao_26_107693` | GAO | 2026 | 84/84 | `aviation_cybersecurity` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `gao_16_122` | GAO | 2015 | 85/85 | `public_health` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `gao_27_108458` | GAO | 2026 | 70/70 | `ai_governance` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `nasa_20180000927` | NASA NTRS | 2018 | 22/22 | `energy_engineering` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `nasa_20230009302` | NASA NTRS | 2023 | 4/4 | `energy_engineering` | US-Gov-PD (17 USC 105) | `dev` | Eligible |
| `nasa_20230015788` | NASA NTRS | 2023 | 16/16 | `energy_engineering` | US-Gov-PD (17 USC 105) | `dev` | Eligible |
| `nasa_20205006303` | NASA NTRS | 2020 | 25/25 | `energy_engineering` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `usgs_sir_2026_5086` | USGS | 2026 | 59/60 | `earth_environmental` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `usgs_fs_2026_3032` | USGS | 2026 | 4/4 | `earth_environmental` | US-Gov-PD (17 USC 105) | `held_out` | Eligible |
| `plos_pmed_1002599` | PLOS | 2018 | 27/27 | `public_health` | `CC-BY-4.0` | `held_out` | Eligible |
| `plos_pone_0122310` | PLOS | 2015 | 14/14 | `energy_engineering` | `CC-BY-4.0` | `held_out` | Eligible |
| `plos_pwat_0000516` | PLOS | 2026 | 20/20 | `earth_environmental` | `CC-BY-4.0` | `held_out` | Eligible |
| `plos_pone_0081648` | PLOS | 2013 | 26/26 | `earth_environmental` | `CC-BY-4.0` | `held_out` | Eligible |
| `plos_pmed_1002804` | PLOS | 2019 | 4/4 | `public_health` | `CC-BY-4.0` | `held_out` | Eligible |
| `plos_pclm_0000968` | PLOS | 2026 | 11/11 | `public_health` | `CC-BY-4.0` | `dev` | Eligible |
| `plos_pclm_0000370` | PLOS | 2025 | 28/28 | `institutional_policy` | `CC-BY-4.0` | `held_out` | Eligible |
| `usgs_sir_2026_5062` | USGS | 2026 | 0/0 | `earth_environmental` | US-Gov-PD | `excluded` | Excluded (>25 MiB: 60.5 MB) |
| `usgs_pp_1894_g` | USGS | 2026 | 0/0 | `earth_environmental` | US-Gov-PD | `excluded` | Excluded (>25 MiB: 182.2 MB) |
| `usgs_sir_2026_5078` | USGS | 2026 | 0/0 | `earth_environmental` | US-Gov-PD | `excluded` | Excluded (>25 MiB: 46.7 MB) |
| `plos_pone_0297529_retracted` | PLOS | 2024 | 0/0 | `energy_engineering` | `CC-BY-4.0` | `excluded` | Excluded (retracted article) |
| `financebench_sample_excluded` | Patronus AI | 2023 | 0/0 | `economics_finance` | Non-Commercial / CC-BY-NC-ND | `excluded` | Excluded (restricted license) |

---

## 4. Limitations & Shortfalls
- **Target Shortfall (Honest Reporting):** `24` eligible PDFs (`17` held-out clusters) were acquired vs. the provisional planning target of `30–40` PDFs (`>= 20` held-out clusters) because `3` USGS reports exceeded the 25 MiB size cap and restrictive/retracted candidates were excluded rather than padding the corpus. Additional lightweight public-domain reports (e.g., CBO/CDC/NREL) can be added in P7-R3 if `>= 20` held-out clusters are desired.
- **Presentation Slides:** `nasa_20205006303` passed automated text thresholds (`25/25` pages), but presentation-format PDFs can have fragmented bullet layout and should be used cautiously during question authoring.
- **Distribution Blocker:** `pymupdf==1.28.2` AGPLv3/commercial licensing remains an unresolved application distribution blocker.
