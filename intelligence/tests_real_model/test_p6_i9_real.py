"""Real-model tests for P6-I9 semantic MiniLM relevance and unit-aware NLI verification."""

from __future__ import annotations

from intelligence.config.settings import EmbeddingConfig, ModelProviderConfig
from intelligence.embeddings import PINNED_MODEL_REVISION, SentenceTransformersProvider
from intelligence.pipeline.contracts import EvidenceReference, GeneratedClaim
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.verification import (
    DebertaNLIProvider,
    NLIEvidenceVerifier,
    VerificationPolicyConfig,
    assess_claim_relevance,
)


def test_real_minilm_semantic_relevance_paraphrase_and_injection_guard() -> None:
    embedder = SentenceTransformersProvider(revision=PINNED_MODEL_REVISION, local_files_only=True)
    emb_cfg = EmbeddingConfig(device="cpu", batch_size=8, normalize_embeddings=True)

    # Zero-stem paraphrase from P6-I9 Stage C
    res = assess_claim_relevance(
        "Hydrogen oxidation happens faster in the presence of platinum nanoparticles.",
        "How does the catalyst affect reaction speed?",
        cited_evidence_texts=["Platinum nanoparticles accelerate hydrogen oxidation without being consumed."],
        embedder=embedder,
        embedding_config=emb_cfg,
    )
    assert res.relevant is True
    assert res.semantic_similarity is not None and res.semantic_similarity >= 0.35

    # Irrelevant claim remains rejected
    res_irrel = assess_claim_relevance(
        "Copper wiring exhibits low electrical resistance.",
        "How does the catalyst affect reaction speed?",
        cited_evidence_texts=["Copper wiring exhibits low electrical resistance."],
        embedder=embedder,
        embedding_config=emb_cfg,
    )
    assert res_irrel.relevant is False

    # Unit-aware NLI verifier catches 120 Pa vs 120 kPa even when NLI logits might favor entailment
    scope = RetrievalAuthorizationScope(
        workspace_id="ws_1",
        authorized_document_ids=frozenset({"doc_1"}),
        expected_document_versions={"doc_1": 1},
    )
    ev = EvidenceReference(
        evidence_id="ev_press",
        document_id="doc_1",
        document_version=1,
        chunk_id="chk_1",
        page_number=1,
        original_text="Vacuum chamber pressure was maintained at 120 kPa.",
    )
    verifier = NLIEvidenceVerifier(
        nli_provider=DebertaNLIProvider(local_files_only=True),
        policy=VerificationPolicyConfig(),
        relevance_embedder=embedder,
        relevance_embedding_config=emb_cfg,
    )
    ver_res = verifier.verify_claims_with_scope(
        claims=[
            GeneratedClaim(
                claim_id="c_bad",
                claim_text="Vacuum chamber pressure was maintained at 120 Pa.",
                cited_evidence_ids=["ev_press"],
            )
        ],
        evidence_by_id={"ev_press": ev},
        config=ModelProviderConfig(),
        authorization_scope=scope,
        question_text="What was the chamber pressure?",
    )
    assert ver_res[0].state == "contradicted"
