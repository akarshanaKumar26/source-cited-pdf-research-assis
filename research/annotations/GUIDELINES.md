# Annotation Guidelines (Draft — Phase 1)

1. **Gold Evidence Identification:** Record exact `document_id`, `document_version`, 1-based physical `page_number`, and verbatim `original_text` span for every answerable question.
2. **Unanswerable Questions:** Explicitly label questions whose answers are absent from or contradicted by the corpus so `abstention_precision`, `abstention_recall`, and `false_abstention_rate` can be measured objectively.
3. **Claim-Level Labeling:** Label each atomic claim as `supported`, `contradicted`, or `insufficient` relative to its cited evidence only (not parametric world knowledge).
4. **Copyright & Privacy:** Never commit copyrighted papers or private user PDFs to `research/datasets/`.
