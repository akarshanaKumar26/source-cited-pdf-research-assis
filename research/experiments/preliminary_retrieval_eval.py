"""Preliminary synthetic PDF-to-retrieval evaluation (dense vs. sparse vs. hybrid RRF).

NOTE: This is a small synthetic validation script, NOT final research evaluation.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import fitz

from intelligence.chunking.token_chunker import (
    EXPECTED_TOKENIZER_SHA256,
    PINNED_TOKENIZER_REVISION,
    MiniLMTokenChunker,
)
from intelligence.config.settings import EmbeddingConfig, RetrievalConfig
from intelligence.embeddings import (
    EXPECTED_EMBEDDING_DIMENSION,
    PINNED_MODEL_REVISION,
    SentenceTransformersProvider,
)
from intelligence.ingestion.pymupdf_extractor import PyMuPDFExtractor
from intelligence.pipeline.contracts import RetrievedEvidence
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.preprocessing.normalizer import DeterministicTextNormalizer
from intelligence.retrieval.dense import (
    FaissDenseRetriever,
    FaissVectorStore,
    RetrievalAuthorizationScope,
)
from intelligence.retrieval.fusion import RRFHybridRetriever
from intelligence.retrieval.sparse import BM25SparseRetriever, BM25SparseStore


def _create_pdf(path: Path, pages: list[str]) -> Path:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def _compute_metrics(
    hits_by_query: list[tuple[list[RetrievedEvidence], set[str], float]],
) -> dict[str, float]:
    n = len(hits_by_query)
    r1 = r3 = r5 = mrr = 0.0
    latencies: list[float] = []
    for hits, relevant_ids, latency_ms in hits_by_query:
        latencies.append(latency_ms)
        ranked_ids = [h.evidence.chunk_id for h in hits]
        if any(cid in relevant_ids for cid in ranked_ids[:1]):
            r1 += 1.0
        if any(cid in relevant_ids for cid in ranked_ids[:3]):
            r3 += 1.0
        if any(cid in relevant_ids for cid in ranked_ids[:5]):
            r5 += 1.0
        for rank_idx, cid in enumerate(ranked_ids[:5], start=1):
            if cid in relevant_ids:
                mrr += 1.0 / rank_idx
                break
    return {
        "queries": n,
        "recall_at_1": round(r1 / n, 4),
        "recall_at_3": round(r3 / n, 4),
        "recall_at_5": round(r5 / n, 4),
        "mrr_at_5": round(mrr / n, 4),
        "mean_latency_ms": round(sum(latencies) / n, 3),
    }


def run_preliminary_evaluation() -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="scpdf_prelim_eval_") as tmp_dir:
        root = Path(tmp_dir)
        pdf_energy_v1 = _create_pdf(
            root / "energy_v1.pdf",
            ["Archived draft: early sodium-ion cells operated at 110 Wh/kg."],
        )
        pdf_energy_v2 = _create_pdf(
            root / "energy_v2.pdf",
            [
                "Silicon-anode lithium batteries store electrical charge at 340 Wh/kg.",
                "Grid-scale pumped hydro reservoirs balance seasonal renewable generation.",
                "Inverter specification INV-7742B enforces 98.6% conversion efficiency.",
            ],
        )
        pdf_biomed = _create_pdf(
            root / "biomed.pdf",
            [
                "Monoclonal antibody MAb-904X binds selectively to CD47 surface receptors.",
                "Mitochondrial ATP synthase phosphorylates ADP using a transmembrane proton gradient.",
                "Clinical trial NCT-0581294 enrolled 240 patients across four oncology centers.",
            ],
        )
        pdf_distractor = _create_pdf(
            root / "distractor.pdf",
            [
                "Battery shipping regulations require UN3480 hazard labels on cargo pallets.",
                "Hospital pharmacy inventory audits occur every Tuesday morning.",
            ],
        )
        pdf_secret = _create_pdf(
            root / "secret.pdf",
            [
                "Restricted memo: INV-7742B and NCT-0581294 internal pricing schedule.",
            ],
        )

        orch = IntelligenceOrchestrator(
            extractor=PyMuPDFExtractor(),
            normalizer=DeterministicTextNormalizer(),
            chunker=MiniLMTokenChunker(local_files_only=True),
        )
        _, c_e1 = orch.extract_and_chunk_document(pdf_energy_v1, "doc_energy", 1)
        _, c_e2 = orch.extract_and_chunk_document(pdf_energy_v2, "doc_energy", 2)
        _, c_bio = orch.extract_and_chunk_document(pdf_biomed, "doc_biomed", 1)
        _, c_dis = orch.extract_and_chunk_document(pdf_distractor, "doc_distractor", 1)
        _, c_sec = orch.extract_and_chunk_document(pdf_secret, "doc_secret", 1)

        all_ws_chunks = c_e1 + c_e2 + c_bio + c_dis + c_sec
        embedder = SentenceTransformersProvider(
            revision=PINNED_MODEL_REVISION, local_files_only=True
        )
        emb_cfg = EmbeddingConfig(device="cpu", batch_size=16, normalize_embeddings=True)
        # Warm model once so one-time weight load is excluded from per-query latency.
        embedder.embed_texts(["warmup"], emb_cfg)

        vectors = embedder.embed_texts([c.text for c in all_ws_chunks], emb_cfg)
        faiss_store = FaissVectorStore(dimension=EXPECTED_EMBEDDING_DIMENSION)
        faiss_store.add_chunks("ws_eval", all_ws_chunks, vectors)

        bm25_store = BM25SparseStore(k1=1.5, b=0.75)
        bm25_store.add_chunks("ws_eval", all_ws_chunks)

        dense = FaissDenseRetriever(
            vector_store=faiss_store,
            embedder=embedder,
            embedding_config=emb_cfg,
            retrieval_config=RetrievalConfig(
                retrieval_config_id="dense_top5_v1", method="dense", top_k=5
            ),
        )
        sparse = BM25SparseRetriever(
            sparse_store=bm25_store,
            retrieval_config=RetrievalConfig(
                retrieval_config_id="sparse_top5_v1", method="sparse", top_k=5
            ),
        )
        hybrid = RRFHybridRetriever(
            dense_retriever=dense,
            sparse_retriever=sparse,
            retrieval_config=RetrievalConfig(
                retrieval_config_id="hybrid_rrf_top5_v1",
                method="hybrid_rrf",
                top_k=5,
                rrf_k=60,
            ),
            dense_candidate_k=10,
            sparse_candidate_k=10,
        )

        scope = RetrievalAuthorizationScope(
            workspace_id="ws_eval",
            authorized_document_ids=frozenset({"doc_energy", "doc_biomed", "doc_distractor"}),
            expected_document_versions={"doc_energy": 2, "doc_biomed": 1, "doc_distractor": 1},
        )

        eval_cases: list[tuple[str, str, set[str]]] = [
            ("q1_para_battery", "What energy density do silicon-anode cells achieve?", {c_e2[0].chunk_id}),
            ("q2_para_hydro", "How is excess wind and solar power stored across seasons?", {c_e2[1].chunk_id}),
            ("q3_id_inverter", "INV-7742B efficiency specification", {c_e2[2].chunk_id}),
            ("q4_id_mab", "Which receptor does MAb-904X target?", {c_bio[0].chunk_id}),
            ("q5_para_atp", "How do cells synthesize energy from a proton gradient?", {c_bio[1].chunk_id}),
            ("q6_id_trial", "How many participants were in NCT-0581294?", {c_bio[2].chunk_id}),
            ("q7_dist_labels", "What hazard label is needed to ship battery pallets?", {c_dis[0].chunk_id}),
            ("q8_dist_audit", "When are hospital pharmacy inventory checks performed?", {c_dis[1].chunk_id}),
        ]

        modes = {"dense": dense, "sparse": sparse, "hybrid_rrf": hybrid}
        summary: dict[str, dict[str, float]] = {}
        examples: list[dict[str, object]] = []

        for mode_name, retriever in modes.items():
            per_query: list[tuple[list[RetrievedEvidence], set[str], float]] = []
            for qid, qtext, rel_ids in eval_cases:
                t0 = time.perf_counter()
                hits = retriever.retrieve_authorized(
                    query_id=f"{mode_name}_{qid}",
                    query_text=qtext,
                    top_k=5,
                    authorization_scope=scope,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                for h in hits:
                    assert h.evidence.document_id != "doc_secret"
                    assert not (h.evidence.document_id == "doc_energy" and h.evidence.document_version == 1)
                per_query.append((hits, rel_ids, elapsed_ms))
                if qid in {"q1_para_battery", "q3_id_inverter", "q6_id_trial"}:
                    examples.append(
                        {
                            "mode": mode_name,
                            "query_id": qid,
                            "query_text": qtext,
                            "top_3": [
                                {
                                    "rank": h.rank,
                                    "document_id": h.evidence.document_id,
                                    "document_version": h.evidence.document_version,
                                    "page_number": h.evidence.page_number,
                                    "chunk_id": h.evidence.chunk_id,
                                    "score": round(h.score, 6),
                                }
                                for h in hits[:3]
                            ],
                        }
                    )
            summary[mode_name] = _compute_metrics(per_query)

        # Negative / unanswerable query check
        no_rel = {
            mode_name: len(
                retriever.retrieve_authorized(
                    query_id=f"{mode_name}_q_unrel",
                    query_text="medieval Byzantine coinage metallurgy",
                    top_k=5,
                    authorization_scope=scope,
                )
            )
            for mode_name, retriever in modes.items()
        }

        return {
            "preliminary_synthetic_validation": True,
            "model_revision": PINNED_MODEL_REVISION,
            "tokenizer_revision": PINNED_TOKENIZER_REVISION,
            "tokenizer_sha256": EXPECTED_TOKENIZER_SHA256,
            "rrf_k": 60,
            "candidate_depths": {"dense": 10, "sparse": 10},
            "top_k": 5,
            "metrics_by_mode": summary,
            "no_relevant_query_hit_counts": no_rel,
            "sample_examples": examples,
        }


if __name__ == "__main__":
    print(json.dumps(run_preliminary_evaluation(), indent=2))
