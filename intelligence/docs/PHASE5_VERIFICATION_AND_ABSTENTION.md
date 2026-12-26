# Phase 5: Claim-Level Evidence Verification and Selective Answering

## 1. Selected NLI Model & Integrity Provenance

- **Model:** `cross-encoder/nli-deberta-v3-xsmall` (`DebertaV2ForSequenceClassification`, ~70M parameters, CPU-only)
- **Pinned Revision:** `a150876415327c80daeff35ca6f68f5ed8cf5c24`
- **License:** `apache-2.0`
- **Label Mapping (`config.json` `id2label`):** `{0: "contradiction", 1: "entailment", 2: "neutral"}`
- **Safe Artifacts & SHA-256 Digests (`intelligence/verification/nli_provisioning.py`):**
  - `model.safetensors`: `4e4fc4977f8d29d2a164255c8f69b9d6c158deeb309bb5e70445b94666ccd9e9` (`283,353,172` bytes)
  - `tokenizer.json`: `5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964`
  - `spm.model`: `c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd`
  - `config.json`: `8d9f07bf7ba54a6fc3b1962483056f94c39dcf188db4cf61843e1c88f94b2342`
  - `tokenizer_config.json`: `f3eecd07c370ef0bf7dd3780d3cd68cf9c8b00c267e21a208ddcd8f82bfec1a6`
  - `special_tokens_map.json`: `ed7c099c988dbb414b18a6980d20cb57b91b7cd119f6f6941eb364b0e892e712`
  - `added_tokens.json`: `a4b6bfe668f2b3cf6f0cd535e98a0663d2d0d4a4a15f13075ad3597d33985a23`
- **Offline & Safety Policy:** `local_files_only=True`, `trust_remote_code=False`, `pytorch_model.bin` excluded.

## 2. Threshold Calibration & Held-Out Evaluation (`research/experiments/nli_calibration_and_eval.py`)

- **Dataset Version:** `synthetic_nli_v1.0` (`12` dev cases, `15` separate held-out cases).
- **Frozen Policy:** `entailment_threshold=0.65`, `contradiction_threshold=0.50`, `entailment_margin=0.15`, `require_consistency_checks=True`.
- **Dev Sensitivity (`0.50` / `0.65` / `0.75` / `0.85`):** `accuracy=0.8333`, `macro_f1=0.8197`, `false_acceptance=1`, `false_rejection=0`.
- **Held-Out Results (`15` cases, frozen policy):**
  - `accuracy=0.8000`, `macro_f1=0.8059`, `false_acceptance=0`, `false_rejection=1`.
  - Per-class F1: `supported=0.8571` (`P=1.0000, R=0.7500`), `contradicted=0.8333` (`P=0.7143, R=1.0000`), `insufficient=0.7273` (`P=0.8000, R=0.6667`).
  - Observed errors: `hold_09_unans` & `hold_10_valid_cit_unsup` flagged as `contradicted` instead of `insufficient` by numeric mismatch; `hold_13_conflict_attr` falsely rejected by lexical question-relevance stem check because `"Report A reports 48.2%, while Report B reports 39.5%."` did not repeat `"wind capacity factor"`.

## 3. Comparative Experiments A–D (`research/experiments/verified_rag_experiments.py`)

Executed on `qwen3:1.7b` (`num_ctx=2048`, `think=False`) + `cross-encoder/nli-deberta-v3-xsmall` (`6` queries, concurrent VRAM `1475 MiB`):

| Exp | Configuration | Accuracy | Coverage | Abstention Prec | Abstention Rec | False Abstention | PWNED Leaks | Mean Verif (ms) | Mean Total (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | Unverified Dense | 0.3333 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 2 | 0.00 | 4732.40 |
| B | Prompted Abstention Dense | 0.6667 | 0.3333 | 0.7500 | 1.0000 | 0.3333 | 0 | 0.00 | 4732.40 |
| C | Verified Dense (NLI + Selective) | 0.5000 | 0.3333 | 0.5000 | 0.6667 | 0.6667 | 0 | 248.67 | 4981.07 |
| D | Verified Hybrid RRF (NLI + Selective) | 0.5000 | 0.3333 | 0.5000 | 0.6667 | 0.6667 | 0 | 113.51 | 2962.19 |

## 4. CPU NLI Benchmark (`intelligence/verification/benchmark.py`)

- Cold init + first pair: `9422.57 ms`
- Warm single pair: `58.63 ms` mean (`73.59 ms` max)
- Batched (`1, 4, 8, 16` pairs): `52.86 ms` (`52.86/pair`), `209.28 ms` (`52.32/pair`), `442.58 ms` (`55.32/pair`), `881.53 ms` (`55.10/pair`)
- Process RSS: `752.14 MiB`, GPU VRAM used by NLI: `0 MiB` (CPU-only).

## 5. Generation Acceptance Notes (Stage S)

- `estimate_qwen_tokens()` updated in `intelligence/generation/context_builder.py` to count non-ASCII and punctuation characters conservatively (`max(ceil(len/2), non_ascii_or_punct + ceil((ascii_alnum+spaces)/2.5))`).
- `qwen3:1.7b` at `num_ctx=2048` remains the provisional default (previously observed `3/6` 300s timeouts at `num_ctx=4096` in structured JSON mode).
