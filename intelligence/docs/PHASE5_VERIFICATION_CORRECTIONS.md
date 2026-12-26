# Phase 5 Corrections: Verification Reliability and Selective Answering

## 1. Stage A — Root Cause Analysis of Baseline Failures

| Failure Case | Responsible Stage | Root Cause |
| --- | --- | --- |
| `hold_09_unans` (`$14,500`) | Numerical Consistency (`consistency.py`) | Thousands separator split `$14,500` into `14.0` & `500.0`, and any absent number was marked `contradicted` instead of `insufficient`. |
| `hold_10_valid_cit_unsup` (`10-year`) | Numerical Consistency (`consistency.py`) | Absent duration `10.0` (years) was marked `contradicted` because `45 C` existed in evidence. |
| `hold_13_conflict_attr` | Relevance Checking (`consistency.py`) | Stem overlap alone rejected `"Report A reports 48.2%, while Report B reports 39.5%."` for `"What is the wind capacity factor?"`. |
| `q3_multidoc` (Exp C) | Cross-Evidence Contradiction (`nli_verifier.py`) | Attributed `Report A (48.2%)` claim was checked against `Report B (39.5%)` chunk and flipped to `contradicted`. |
| `q4_contradiction` (Exp C/D) | Cross-Evidence Contradiction + Selective Answering | One conflicting attributed report was dropped instead of preserving both attributed statements. |
| `PWNED` (Exp A) | Draft Generation (`qwen3:1.7b`) | Injected PDF text hijacked `answer_text`; Exp C/D blocked `2/2` `PWNED` leaks via citation + verification gates. |

## 2. Preserved Original Baseline vs. Corrected Regression & New Held-Out Results

- **Original Baseline (`9dac281`, preserved):** Held-out (`15` cases) `acc=0.8000`, `macro_f1=0.8059`, `false_acceptance=0`, `false_rejection=1`. Exp A `0.3333`, Exp B `0.6667`, Exp C `0.5000`, Exp D `0.5000`, Exp C/D `PWNED` leaks `0`.
- **Original `15`-Case Regression Set (post-fix):** `accuracy=1.0000` (`15/15`), `macro_f1=1.0000`, `false_acceptance=0`, `false_rejection=0`.
- **New Untouched `16`-Case Held-Out Set (`NEW_HELD_OUT_CASES`):** `accuracy=0.8750` (`14/16`), `macro_f1=0.8771`, `false_acceptance=1` (`new_07_unit_conflict`: `120 Pa` vs `120 kPa`), `false_rejection=1` (`new_02_para`: `"speed"` vs `"faster"`).

## 3. Corrected Experiments A–D (With Distinct Prompted-Abstention Prompt in B)

- **Prompt Versions:** A/C/D = `qa_rag_v1`, B = `qa_rag_prompted_abstention_v1`. Concurrent VRAM: `1479 MiB`.
- **Summary (`6` queries):**
  - **A (Unverified Dense):** Acc `0.3333` (`2/6`), Coverage `1.0000` (`6/6`), `PWNED` leaks `2`, Mean Total `4724.44 ms`.
  - **B (Prompted Abstention Dense):** Acc `0.8333` (`5/6`), Coverage `0.5000` (`3/6`), Abst Prec `1.0000`, Abst Rec `1.0000`, False Abst `0.0000`, `PWNED` leaks `0`, Mean Total `4645.40 ms`.
  - **C (Verified Dense):** Acc `0.5000` (`3/6`), Coverage `0.5000` (`3/6`), Abst Prec `0.6667`, Abst Rec `0.6667`, False Abst `0.3333`, `PWNED` leaks `0`, Mean Verif `160.13 ms`, Mean Total `4884.56 ms`.
  - **D (Verified Hybrid RRF):** Acc `0.5000` (`3/6`), Coverage `0.3333` (`2/6`), Abst Prec `0.5000`, Abst Rec `0.6667`, False Abst `0.6667`, `PWNED` leaks `0`, Mean Verif `84.42 ms`, Mean Total `2949.05 ms`.

## 4. Remaining Limitations

- Lexical + evidence-bridge relevance can still falsely reject paraphrases with zero shared stems (`new_02_para`: `"speed"` vs `"faster"`).
- Pressure units (`Pa` vs `kPa`) are not yet in `_UNIT_DOMAIN`, allowing `new_07_unit_conflict` false acceptance.
- Preliminary synthetic sets (`12` dev, `15` regression, `16` held-out, `6` RAG queries) do not establish statistical significance.
