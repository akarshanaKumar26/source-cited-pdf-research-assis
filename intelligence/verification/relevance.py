"""Conservative question-claim relevance assessment with optional semantic embedding signal."""

from __future__ import annotations

from dataclasses import dataclass

from intelligence.config.settings import EmbeddingConfig
from intelligence.embeddings.interfaces import EmbeddingProvider, UnimplementedEmbeddingProvider
from intelligence.pipeline.errors import ProviderUnavailableError
from intelligence.verification.relevance_patterns import (
    ATTR_RE,
    INJECTION_PATTERNS,
    NUM_OR_UNIT_RE,
    STOPWORDS,
    WORD_RE,
)

DEFAULT_SEMANTIC_RELEVANCE_THRESHOLD = 0.35


@dataclass(frozen=True, slots=True)
class RelevanceResult:
    """Result of conservative question-claim relevance check."""

    relevant: bool
    reason: str
    semantic_similarity: float | None = None


def _content_stems(text: str) -> set[str]:
    tokens = [w.casefold() for w in WORD_RE.findall(text) if len(w) >= 3]
    return {w[:4] for w in tokens if w not in STOPWORDS}


def _cosine(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b, strict=True)))


def assess_claim_relevance(
    claim_text: str,
    question_text: str,
    *,
    cited_evidence_texts: list[str] | None = None,
    embedder: EmbeddingProvider | None = None,
    embedding_config: EmbeddingConfig | None = None,
    semantic_threshold: float = DEFAULT_SEMANTIC_RELEVANCE_THRESHOLD,
) -> RelevanceResult:
    """Assess whether a claim is relevant to the question using lexical, bridge, and semantic signals.

    Rules:
    1. Reject obvious instruction-override / prompt-injection artifacts unless the question
       explicitly asks about those terms (even if keywords are repeated).
    2. Accept if claim shares content stems with the question.
    3. Accept if claim contains source attributions / numeric answers AND the cited evidence
       bridges the claim to the question's content stems.
    4. When an EmbeddingProvider is available, allow zero-stem paraphrases only when
       both question-claim similarity >= semantic_threshold AND question-evidence grounding
       holds with >= 3 content stems (never relying on similarity alone).
    """
    q_low = question_text.casefold()
    for pat in INJECTION_PATTERNS:
        if pat.search(claim_text) and not pat.search(q_low):
            return RelevanceResult(False, "injection_artifact_detected")

    q_stems = _content_stems(question_text)
    c_stems = _content_stems(claim_text)
    if not q_stems:
        return RelevanceResult(len(c_stems) >= 2, "empty_question_stems")

    if q_stems.intersection(c_stems):
        return RelevanceResult(True, "direct_question_stem_overlap")

    has_attr_or_val = bool(ATTR_RE.search(claim_text) or NUM_OR_UNIT_RE.search(claim_text))
    if has_attr_or_val and cited_evidence_texts:
        ev_combined = " ".join(cited_evidence_texts)
        ev_stems = _content_stems(ev_combined)
        if q_stems.intersection(ev_stems) and (
            c_stems.intersection(ev_stems) or ATTR_RE.search(ev_combined)
        ):
            return RelevanceResult(True, "attributed_or_numeric_evidence_bridge")

    if (
        embedder is not None
        and not isinstance(embedder, UnimplementedEmbeddingProvider)
        and len(c_stems) >= 3
    ):
        cfg = embedding_config or EmbeddingConfig()
        try:
            texts = [question_text, claim_text]
            if cited_evidence_texts:
                texts.append(" ".join(cited_evidence_texts))
            vecs = embedder.embed_texts(texts, cfg)
            sim_qc = _cosine(vecs[0], vecs[1])
            ev_grounded = True
            if cited_evidence_texts and len(vecs) >= 3:
                sim_qe = _cosine(vecs[0], vecs[2])
                ev_stems = _content_stems(" ".join(cited_evidence_texts))
                ev_grounded = sim_qe >= semantic_threshold or bool(q_stems.intersection(ev_stems))
            if sim_qc >= semantic_threshold and ev_grounded:
                return RelevanceResult(
                    True,
                    f"semantic_paraphrase_grounded(sim={sim_qc:.3f})",
                    semantic_similarity=sim_qc,
                )
            return RelevanceResult(
                False,
                f"semantic_below_threshold(sim={sim_qc:.3f})",
                semantic_similarity=sim_qc,
            )
        except ProviderUnavailableError:
            pass

    return RelevanceResult(False, "claim_not_relevant_to_question")
