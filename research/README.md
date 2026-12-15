# Research Evaluation Foundation

This directory houses datasets, annotations, baselines, experiment configurations, evaluation scripts, notebooks, and results for:

> **An Evidence-Verified Retrieval-Augmented Framework for Source-Cited Question Answering over PDF Documents**

## Planned Experiment Groups

- **Group A:** Dense citation-based RAG without separate verification.
- **Group B:** Dense citation-based RAG with prompted abstention.
- **Group C:** Dense citation-based RAG with claim-level verification and selective answering.
- **Group D (Optional):** Hybrid retrieval (dense + sparse BM25 via Reciprocal Rank Fusion) with claim-level verification.

## Planned Evaluation Metrics

- **Evidence Recall@k**
- **Answer Correctness**
- **Answer Completeness**
- **Citation Support Rate**
- **Citation Coverage**
- **Unsupported-Claim Rate**
- **Abstention Precision and Recall**
- **False Abstention Rate**
- **Answer Coverage**
- **Response Latency**
- **Verification Overhead**

## Reproducibility Policy

All experiment runs must record exact model versions, prompt templates, retrieval parameters (`k`, fusion weights, chunk size/overlap), and configuration files alongside CSV/JSON result artifacts. Never fabricate or cherry-pick research results.
