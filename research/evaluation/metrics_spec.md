# Evaluation Metrics & Experiment Groups Specification

## Experiment Groups

- **Group A:** Dense citation-based RAG without separate verification (`enable_verification=false`, `allow_abstention=false`).
- **Group B:** Dense citation-based RAG with prompted abstention (`enable_verification=false`, `allow_abstention=true`).
- **Group C:** Dense citation-based RAG with claim-level verification and selective answering (`enable_verification=true`, `allow_abstention=true`).
- **Group D (Optional):** Hybrid retrieval (dense + sparse BM25 via RRF) with claim-level verification (`enable_verification=true`, `allow_abstention=true`).

## Evaluation Metrics

1. `evidence_recall_at_k` — Fraction of gold evidence passages retrieved in top-k.
2. `answer_correctness` — Factual accuracy of non-abstained answers against gold reference.
3. `answer_completeness` — Coverage of expected key points in non-abstained answers.
4. `citation_support_rate` — Fraction of cited claims actually entailed by their cited evidence.
5. `citation_coverage` — Fraction of retained claims carrying at least one valid citation.
6. `unsupported_claim_rate` — Fraction of generated/retained claims not supported by cited evidence.
7. `abstention_precision` — Fraction of abstentions that were genuinely unanswerable/unsupported.
8. `abstention_recall` — Fraction of genuinely unanswerable questions where the system abstained.
9. `false_abstention_rate` — Fraction of answerable questions where the system abstained unnecessarily.
10. `answer_coverage` — Fraction of questions receiving a non-abstained answer.
11. `response_latency_ms` — End-to-end query latency.
12. `verification_overhead_ms` — Additional latency attributable to claim-level verification.
