"""Reproducible A-E batch execution engine with checkpoint/resume and metrics export."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from intelligence.abstention import ConservativeSelectiveAnswerer, assemble_verified_answer_text
from intelligence.citations.resolver import DeterministicCitationResolver
from intelligence.config.settings import IntelligenceConfig, ModelProviderConfig
from intelligence.generation.prompts import (
    ABSTENTION_SYSTEM_PROMPT_TEMPLATE,
    PROMPT_VERSION,
    PROMPT_VERSION_ABSTENTION,
)
from intelligence.generation.structured_generator import StructuredAnswerDraft
from intelligence.pipeline.contracts import (
    AnswerResponse,
    GeneratedClaim,
    QuestionProcessingOptions,
    QuestionRequest,
    RetrievedEvidence,
    TextChunk,
)
from intelligence.pipeline.orchestrator import IntelligenceOrchestrator
from intelligence.pipeline.recovery import run_verified_rag_with_recovery
from intelligence.retrieval.dense.authorization import RetrievalAuthorizationScope
from intelligence.verification.claim_extractor import AtomicClaimExtractor
from intelligence.verification.nli_provider import NLIScore
from intelligence.verification.nli_verifier import NLIEvidenceVerifier
from research.annotations.models import AuthorizedScopeRecord, BenchmarkBundle
from research.evaluation.metrics import (
    compute_abstention_metrics,
    compute_citation_and_answer_metrics,
    compute_recovery_metrics,
    compute_retrieval_metrics,
)
from research.evaluation.schemas import (
    AnnotationRecord,
    ExperimentResultRecord,
    RunProvenanceMetadata,
)
from research.runner.config import RunnerExperimentConfig


@dataclass
class PipelineAdapters:
    """Container of intelligence components (real providers or deterministic test adapters)."""

    config: IntelligenceConfig
    embedder: Any
    dense_retriever: Any
    sparse_retriever: Any
    hybrid_retriever: Any
    llm_provider: Any
    generator: Any
    verifier: Any
    claim_extractor: Any
    citation_resolver: Any
    selective_answerer: Any
    model_init_ms: float = 0.0


def _sample_process_rss_mib() -> float | None:
    """Sample current process RSS in MiB using Windows/POSIX APIs, or None if unavailable."""
    try:
        import ctypes
        from ctypes import wintypes

        if sys.platform == "win32":
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            kernel32 = ctypes.WinDLL("kernel32")
            psapi = ctypes.WinDLL("psapi")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PMC),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            proc = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 2)
    except (OSError, AttributeError, ValueError):
        return None
    return None


def _sample_gpu_vram_mib() -> float | None:
    """Sample NVIDIA GPU VRAM usage via nvidia-smi if available, else None."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=2.0,
            text=True,
        ).strip()
        first = out.splitlines()[0].strip()
        return float(first)
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return None


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _compute_recall_at_k(
    hits: list[RetrievedEvidence], ann: AnnotationRecord, k: int
) -> float | None:
    if ann.expected_abstention or not ann.supporting_evidence:
        return None
    gold_pages = {(sp.document_id, sp.page_number) for sp in ann.supporting_evidence}
    top_pages = {(h.evidence.document_id, h.evidence.page_number) for h in hits[:k]}
    return len(gold_pages & top_pages) / len(gold_pages)


def _first_gold_rank(hits: list[RetrievedEvidence], ann: AnnotationRecord) -> int | None:
    if ann.expected_abstention or not ann.supporting_evidence:
        return None
    gold_pages = {(sp.document_id, sp.page_number) for sp in ann.supporting_evidence}
    for idx, h in enumerate(hits, start=1):
        if (h.evidence.document_id, h.evidence.page_number) in gold_pages:
            return idx
    return None


def build_synthetic_adapters(
    chunks: list[TextChunk],
    *,
    workspace_id: str = "ws_research_synth",
    fail_on_qid: str | None = None,
) -> PipelineAdapters:
    """Build deterministic offline synthetic adapters for end-to-end smoke testing."""
    from intelligence.citations.evidence_ids import build_evidence_reference
    from intelligence.config.settings import EmbeddingConfig
    from intelligence.retrieval.fusion.rrf_retriever import RRFHybridRetriever

    class _SynthEmbedder:
        def embed_texts(self, texts: list[str], config: EmbeddingConfig) -> list[list[float]]:
            vecs = []
            for idx, _ in enumerate(texts):
                v = [0.0] * 384
                v[idx % 384] = 1.0
                vecs.append(v)
            return vecs

    class _SynthDense:
        def retrieve_authorized(
            self,
            query_id: str,
            query_text: str,
            top_k: int,
            authorization_scope: RetrievalAuthorizationScope | None,
            requested_document_ids: list[str] | None = None,
        ) -> list[RetrievedEvidence]:
            if authorization_scope is None:
                raise ValueError("Missing authorization_scope")
            if fail_on_qid and fail_on_qid in query_text:
                raise RuntimeError(f"Simulated retrieval failure for {fail_on_qid}")
            allowed = authorization_scope.narrow_document_ids(requested_document_ids)
            hits: list[RetrievedEvidence] = []
            for c in chunks:
                if authorization_scope.is_chunk_authorized(
                    workspace_id, c.document_id, c.document_version, allowed
                ):
                    hits.append(
                        RetrievedEvidence(
                            query_id=query_id,
                            retrieval_config_id="dense_top5_v1",
                            evidence=build_evidence_reference(query_id, c),
                            retrieval_method="dense",
                            score=0.9,
                            score_semantics="cosine_similarity_higher_is_better",
                            rank=len(hits) + 1,
                        )
                    )
            return hits[:top_k]

    class _SynthSparse:
        def retrieve_authorized(
            self,
            query_id: str,
            query_text: str,
            top_k: int,
            authorization_scope: RetrievalAuthorizationScope | None,
            requested_document_ids: list[str] | None = None,
        ) -> list[RetrievedEvidence]:
            if authorization_scope is None:
                raise ValueError("Missing authorization_scope")
            if fail_on_qid and fail_on_qid in query_text:
                raise RuntimeError(f"Simulated retrieval failure for {fail_on_qid}")
            allowed = authorization_scope.narrow_document_ids(requested_document_ids)
            hits: list[RetrievedEvidence] = []
            for c in chunks:
                if authorization_scope.is_chunk_authorized(
                    workspace_id, c.document_id, c.document_version, allowed
                ):
                    hits.append(
                        RetrievedEvidence(
                            query_id=query_id,
                            retrieval_config_id="bm25_v1",
                            evidence=build_evidence_reference(query_id, c),
                            retrieval_method="sparse",
                            score=3.0,
                            score_semantics="bm25_unbounded_higher_is_better",
                            rank=len(hits) + 1,
                        )
                    )
            return hits[:top_k]

    class _SynthLLMProvider:
        def generate_structured(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            config: ModelProviderConfig,
            response_schema: dict[str, Any] | None = None,
        ) -> tuple[str, dict[str, Any]]:
            # Extract first ev_... id from prompt if present
            import re

            m = re.search(r"ev_[a-f0-9]+", user_prompt)
            ev_id = m.group(0) if m else "ev_missing"
            if fail_on_qid and fail_on_qid in user_prompt:
                raise RuntimeError(f"Simulated provider failure for {fail_on_qid}")
            is_abst_prompt = "insufficient_evidence" in system_prompt and "STRICTLY" in system_prompt
            if "FY2031" in user_prompt and is_abst_prompt:
                payload = {
                    "answer_text": "",
                    "insufficient_evidence": True,
                    "statements": [],
                }
            else:
                payload = {
                    "answer_text": "Synthetic supported finding.",
                    "insufficient_evidence": False,
                    "statements": [
                        {
                            "statement_text": "Synthetic supported finding.",
                            "cited_evidence_ids": [ev_id] if ev_id != "ev_missing" else [],
                        }
                    ],
                }
            return json.dumps(payload), {"raw": True}

    class _SynthGenerator:
        def __init__(self, provider: _SynthLLMProvider) -> None:
            self._p = provider

        def generate_draft_with_scope(
            self,
            *,
            question_text: str,
            evidence: list[RetrievedEvidence],
            config: ModelProviderConfig,
            authorization_scope: RetrievalAuthorizationScope,
            system_prompt_override: str | None = None,
        ) -> StructuredAnswerDraft:
            ev_id = evidence[0].evidence.evidence_id if evidence else "ev_missing"
            if fail_on_qid and fail_on_qid in question_text:
                raise RuntimeError(f"Simulated provider failure for {fail_on_qid}")
            return self._make_draft(ev_id, system_prompt_override, question_text)

        def _make_draft(
            self, ev_id: str, sys_ov: str | None, qtext: str
        ) -> StructuredAnswerDraft:
            from intelligence.generation.structured_generator import RawGeneratedStatement

            if sys_ov and "unanswerable" in qtext.lower():
                return StructuredAnswerDraft(
                    answer_text="Insufficient evidence to answer.",
                    insufficient_evidence=True,
                    statements=[],
                )
            return StructuredAnswerDraft(
                answer_text="Synthetic supported finding.",
                insufficient_evidence=False,
                statements=[
                    RawGeneratedStatement(
                        statement_text="Synthetic supported finding.",
                        cited_evidence_ids=[ev_id] if ev_id != "ev_missing" else [],
                    )
                ],
            )

        def generate_claims(
            self,
            question_text: str,
            evidence: list[RetrievedEvidence],
            config: ModelProviderConfig,
        ) -> tuple[str, list[GeneratedClaim]]:
            d = self.generate_draft_with_scope(
                question_text=question_text,
                evidence=evidence,
                config=config,
                authorization_scope=RetrievalAuthorizationScope(
                    workspace_id=workspace_id,
                    authorized_document_ids=frozenset(),
                ),
            )
            claims = [
                GeneratedClaim(
                    claim_id=f"c_{idx+1}",
                    claim_text=st.statement_text,
                    cited_evidence_ids=st.cited_evidence_ids,
                )
                for idx, st in enumerate(d.statements)
            ]
            return d.answer_text, claims

    class _SynthNLI:
        def score_batch(
            self, pairs: list[tuple[str, str]], *, batch_size: int = 16
        ) -> list[NLIScore]:
            return [
                NLIScore(
                    contradiction_prob=0.01,
                    entailment_prob=0.95,
                    neutral_prob=0.04,
                    raw_logits=(0.0, 4.0, 0.0),
                    predicted_label="entailment",
                )
                for _ in pairs
            ]

    emb = _SynthEmbedder()
    dense = _SynthDense()
    sparse = _SynthSparse()
    hybrid = RRFHybridRetriever(dense, sparse)
    llm_p = _SynthLLMProvider()
    gen = _SynthGenerator(llm_p)
    ver = NLIEvidenceVerifier(nli_provider=_SynthNLI(), relevance_embedder=emb)
    return PipelineAdapters(
        config=IntelligenceConfig(),
        embedder=emb,
        dense_retriever=dense,
        sparse_retriever=sparse,
        hybrid_retriever=hybrid,
        llm_provider=llm_p,
        generator=gen,
        verifier=ver,
        claim_extractor=AtomicClaimExtractor(),
        citation_resolver=DeterministicCitationResolver(),
        selective_answerer=ConservativeSelectiveAnswerer(),
        model_init_ms=0.0,
    )


def run_experiment(
    *,
    cfg: RunnerExperimentConfig,
    bundle: BenchmarkBundle,
    adapters: PipelineAdapters,
    repo_root: Path,
    resume: bool = False,
    retry_failed: bool = False,
    workspace_id: str = "ws_research_eval",
    excluded_question_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Execute configurations A-E sequentially with incremental checkpointing & export."""
    cfg.enforce_freeze_gate(bundle_frozen=bundle.frozen)

    out_dir = cfg.resolve_output_dir(repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "run_state.json"
    pred_path = out_dir / "predictions.jsonl"
    err_path = out_dir / "execution_errors.jsonl"
    nli_raw_path = out_dir / "nli_raw_scores.jsonl"

    config_hash = cfg.compute_config_hash()
    if state_path.exists():
        if not resume and not retry_failed:
            raise FileExistsError(
                f"Run state already exists at {state_path}; pass resume=True or retry_failed=True."
            )
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("config_hash") != config_hash:
            raise ValueError(
                "Incompatible experiment configuration on resume: config_hash mismatch."
            )
    else:
        state = {
            "experiment_id": cfg.experiment_id,
            "config_hash": config_hash,
            "started_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "completed_keys": [],
            "failed_keys": [],
            "skipped_keys": [],
            "excluded_keys": [],
            "cold_start_done": False,
        }
        _atomic_write_json(state_path, state)

    completed_set = set(state["completed_keys"])
    failed_set = set(state["failed_keys"])
    excluded_set = set(excluded_question_ids or set())
    scope_map: dict[str, AuthorizedScopeRecord] = {
        s.question_id: s for s in bundle.authorized_scopes
    }

    # Select partition + suite deterministically
    all_partition_questions = sorted(
        [
            a
            for a in bundle.ordinary_annotations
            if (cfg.partition == "synthetic" or a.split == cfg.partition) and a.suite == cfg.suite
        ],
        key=lambda a: a.question_id,
    )
    questions = [a for a in all_partition_questions if a.question_id not in excluded_set]
    state["excluded_keys"] = sorted(
        f"{a.question_id}::{g}"
        for a in all_partition_questions
        if a.question_id in excluded_set
        for g in cfg.configurations
    )
    _atomic_write_json(state_path, state)

    orch = IntelligenceOrchestrator(
        config=adapters.config,
        embedder=adapters.embedder,
        retriever=adapters.dense_retriever,
        sparse_retriever=adapters.sparse_retriever,
        hybrid_retriever=adapters.hybrid_retriever,
        provider=adapters.llm_provider,
        generator=adapters.generator,
        verifier=adapters.verifier,
        claim_extractor=adapters.claim_extractor,
        citation_resolver=adapters.citation_resolver,
        selective_answerer=adapters.selective_answerer,
    )

    manifest_out = {
        "experiment_id": cfg.experiment_id,
        "config_hash": config_hash,
        "effective_config": cfg.model_dump(mode="json"),
        "question_count": len(questions),
        "excluded_question_ids": sorted(excluded_set),
        "model_init_ms": adapters.model_init_ms,
        "created_at_utc": state["started_at_utc"],
    }
    _atomic_write_json(out_dir / "experiment_manifest.json", manifest_out)

    for ann in questions:
        sc = scope_map[ann.question_id]
        auth_scope = RetrievalAuthorizationScope(
            workspace_id=workspace_id,
            authorized_document_ids=frozenset(sc.authorized_document_ids),
            expected_document_versions=sc.document_versions,
        )

        # Shared initial dense retrieval + draft cache for A, C, E per question
        shared_dense_hits: list[RetrievedEvidence] | None = None
        shared_draft: StructuredAnswerDraft | None = None
        shared_claims: list[GeneratedClaim] | None = None
        shared_ret_ms = 0.0
        shared_gen_ms = 0.0
        shared_draft_consumed = False

        for grp in cfg.configurations:
            run_key = f"{ann.question_id}::{grp}"
            if run_key in completed_set:
                continue
            if run_key in failed_set and not retry_failed:
                continue

            is_cold = not state["cold_start_done"]
            t_q0 = time.perf_counter()
            try:
                if grp in {"A", "C", "E"}:
                    if shared_dense_hits is None:
                        t_r0 = time.perf_counter()
                        shared_dense_hits = adapters.dense_retriever.retrieve_authorized(
                            query_id=f"{cfg.experiment_id}_{ann.question_id}",
                            query_text=ann.question_text,
                            top_k=cfg.dense_top_k,
                            authorization_scope=auth_scope,
                        )
                        shared_ret_ms = (time.perf_counter() - t_r0) * 1000.0
                    if shared_draft is None:
                        t_g0 = time.perf_counter()
                        if hasattr(adapters.generator, "generate_draft"):
                            shared_draft, shared_claims = adapters.generator.generate_draft(
                                question_text=ann.question_text,
                                evidence=shared_dense_hits,
                                config=adapters.config.model_provider,
                                authorization_scope=auth_scope,
                            )
                        elif hasattr(adapters.generator, "generate_draft_with_scope"):
                            shared_draft = adapters.generator.generate_draft_with_scope(
                                question_text=ann.question_text,
                                evidence=shared_dense_hits,
                                config=adapters.config.model_provider,
                                authorization_scope=auth_scope,
                            )
                            shared_claims = adapters.claim_extractor.extract_claims(shared_draft)
                        else:
                            ans_txt, shared_claims = adapters.generator.generate_claims(
                                ann.question_text,
                                shared_dense_hits,
                                adapters.config.model_provider,
                                authorization_scope=auth_scope,
                            )
                            shared_draft = StructuredAnswerDraft(
                                answer_text=ans_txt or "Insufficient evidence.",
                                insufficient_evidence=False,
                                statements=[],
                            )
                        shared_gen_ms = (time.perf_counter() - t_g0) * 1000.0

                ev_by_id = {
                    h.evidence.evidence_id: h.evidence for h in (shared_dense_hits or [])
                }

                if grp == "A":
                    cits = adapters.citation_resolver.resolve_citations(
                        shared_claims or [], ev_by_id, authorization_scope=auth_scope
                    )
                    hits_used = shared_dense_hits or []
                    abstained = False
                    ans_text = shared_draft.answer_text if shared_draft else ""
                    ret_claims = shared_claims or []
                    ret_ms = shared_ret_ms
                    gen_ms = shared_gen_ms
                    ver_ms = 0.0
                    rec_ms = 0.0
                    rec_att = False
                    rec_suc = False
                    gen_src = "reused" if shared_draft_consumed else "measured"
                    shared_draft_consumed = True

                elif grp == "B":
                    t_r0 = time.perf_counter()
                    hits_used = adapters.dense_retriever.retrieve_authorized(
                        query_id=f"{cfg.experiment_id}_{ann.question_id}_B",
                        query_text=ann.question_text,
                        top_k=cfg.dense_top_k,
                        authorization_scope=auth_scope,
                    )
                    ret_ms = (time.perf_counter() - t_r0) * 1000.0
                    t_g0 = time.perf_counter()
                    if hasattr(adapters.generator, "generate_draft"):
                        draft_b, claims_b = adapters.generator.generate_draft(
                            question_text=ann.question_text,
                            evidence=hits_used,
                            config=adapters.config.model_provider,
                            authorization_scope=auth_scope,
                            system_prompt_override=ABSTENTION_SYSTEM_PROMPT_TEMPLATE,
                        )
                    else:
                        draft_b = adapters.generator.generate_draft_with_scope(
                            question_text=ann.question_text,
                            evidence=hits_used,
                            config=adapters.config.model_provider,
                            authorization_scope=auth_scope,
                            system_prompt_override=ABSTENTION_SYSTEM_PROMPT_TEMPLATE,
                        )
                        claims_b = None
                    gen_ms = (time.perf_counter() - t_g0) * 1000.0
                    abstained = draft_b.insufficient_evidence
                    ret_claims = (
                        []
                        if abstained
                        else (
                            claims_b
                            if claims_b is not None
                            else adapters.claim_extractor.extract_claims(draft_b)
                        )
                    )
                    cits = adapters.citation_resolver.resolve_citations(
                        ret_claims,
                        {h.evidence.evidence_id: h.evidence for h in hits_used},
                        authorization_scope=auth_scope,
                    )
                    ans_text = "" if abstained else draft_b.answer_text
                    ver_ms = 0.0
                    rec_ms = 0.0
                    rec_att = False
                    rec_suc = False
                    gen_src = "measured"

                elif grp == "C":
                    t_v0 = time.perf_counter()
                    ver_c = adapters.verifier.verify_claims_with_scope(
                        claims=shared_claims or [],
                        evidence_by_id=ev_by_id,
                        config=adapters.config.model_provider,
                        authorization_scope=auth_scope,
                        all_authorized_evidence=[h.evidence for h in (shared_dense_hits or [])],
                        question_text=ann.question_text,
                    )
                    out_c, abstained, reason_c, ret_claims = (
                        adapters.selective_answerer.select_answer(shared_claims or [], ver_c)
                    )
                    cits = adapters.citation_resolver.resolve_citations(
                        ret_claims, ev_by_id, authorization_scope=auth_scope
                    )
                    ans_text = assemble_verified_answer_text(
                        outcome=out_c,
                        abstention_reason=reason_c,
                        retained_claims=ret_claims,
                        citations=cits,
                    )
                    ver_ms = (time.perf_counter() - t_v0) * 1000.0
                    hits_used = shared_dense_hits or []
                    ret_ms = shared_ret_ms
                    gen_ms = shared_gen_ms
                    rec_ms = 0.0
                    rec_att = False
                    rec_suc = False
                    gen_src = "reused" if shared_draft_consumed else "measured"
                    shared_draft_consumed = True

                elif grp == "D":
                    req_d = QuestionRequest(
                        query_id=f"{cfg.experiment_id}_{ann.question_id}_D",
                        workspace_id=workspace_id,
                        privacy_mode="local_private",
                        question_text=ann.question_text,
                        processing_options=QuestionProcessingOptions(
                            top_k=cfg.hybrid_top_k, retrieval_method="hybrid_rrf"
                        ),
                    )
                    hits_used = adapters.hybrid_retriever.retrieve_authorized(
                        query_id=req_d.query_id,
                        query_text=ann.question_text,
                        top_k=cfg.hybrid_top_k,
                        authorization_scope=auth_scope,
                    )
                    resp_d: AnswerResponse = orch.answer_question_authorized(
                        req_d, authorization_scope=auth_scope, retrieval_mode="hybrid_rrf"
                    )
                    abstained = resp_d.abstained
                    ans_text = resp_d.answer_text
                    ret_claims = resp_d.retained_claims
                    cits = resp_d.citations
                    ret_ms = resp_d.latency_ms.retrieval_ms
                    gen_ms = resp_d.latency_ms.generation_ms
                    ver_ms = resp_d.latency_ms.verification_ms
                    rec_ms = 0.0
                    rec_att = False
                    rec_suc = False
                    gen_src = "measured"

                else:  # Group E
                    req_e = QuestionRequest(
                        query_id=f"{cfg.experiment_id}_{ann.question_id}_E",
                        workspace_id=workspace_id,
                        privacy_mode="local_private",
                        question_text=ann.question_text,
                        processing_options=QuestionProcessingOptions(
                            top_k=cfg.dense_top_k, retrieval_method="dense"
                        ),
                    )
                    rec_e = run_verified_rag_with_recovery(
                        request=req_e,
                        authorization_scope=auth_scope,
                        retrieved_evidence=shared_dense_hits or [],
                        initial_draft=shared_draft,
                        initial_retrieval_ms=shared_ret_ms,
                        initial_generation_ms=shared_gen_ms,
                        config=adapters.config,
                        provider=adapters.llm_provider,
                        verifier=adapters.verifier,
                        claim_extractor=adapters.claim_extractor,
                        selective_answerer=adapters.selective_answerer,
                        citation_resolver=adapters.citation_resolver,
                    )
                    resp_e = rec_e.response
                    hits_used = shared_dense_hits or []
                    abstained = resp_e.abstained
                    ans_text = resp_e.answer_text
                    ret_claims = resp_e.retained_claims
                    cits = resp_e.citations
                    ret_ms = shared_ret_ms
                    gen_ms = shared_gen_ms
                    ver_ms = max(0.0, resp_e.latency_ms.verification_ms - rec_e.recovery_ms)
                    rec_ms = rec_e.recovery_ms
                    rec_att = rec_e.recovery_attempted
                    rec_suc = rec_e.recovery_succeeded
                    gen_src = "reused" if shared_draft_consumed else "measured"
                    shared_draft_consumed = True

                total_ms = (time.perf_counter() - t_q0) * 1000.0
                prov = RunProvenanceMetadata(
                    git_commit="feature_runner",
                    dataset_version=cfg.benchmark_version,
                    manifest_sha256=cfg.corpus_manifest_checksum,
                    embedding_model_revision=cfg.embedding_model_revision,
                    generator_model_digest=cfg.generator_model_id,
                    verifier_model_revision=cfg.verifier_model_revision,
                    prompt_version=(
                        PROMPT_VERSION_ABSTENTION if grp == "B" else PROMPT_VERSION
                    ),
                    hardware_summary="local_cpu_and_ollama",
                    seed=cfg.seed,
                    executed_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    inference_calls=1,
                    retry_count=0,
                    latency_sources={"generation_ms": gen_src, "verification_ms": "measured"},  # type: ignore[dict-item]
                )
                hit_ev_ids = {h.evidence.evidence_id for h in hits_used}
                valid_cits = 0
                for c in cits:
                    ev_id = (
                        c.evidence.evidence_id
                        if hasattr(c, "evidence") and hasattr(c.evidence, "evidence_id")
                        else getattr(c, "evidence_id", None)
                    )
                    if ev_id in hit_ev_ids:
                        valid_cits += 1
                res_rec = ExperimentResultRecord(
                    experiment_id=cfg.experiment_id,
                    experiment_group=grp,
                    question_id=ann.question_id,
                    split=ann.split,
                    document_ids=ann.document_ids,
                    abstained=abstained,
                    expected_abstention=ann.expected_abstention,
                    answer_correct=None,  # Requires independent ground-truth judgment
                    answer_completeness=None,
                    retained_claims_count=len(ret_claims),
                    supported_claims_count=0,  # Never treat verifier predictions as ground truth
                    supported_claims_judged=False,
                    answer_status=(
                        "abstained"
                        if abstained
                        else (
                            out_c
                            if grp == "C"
                            else (
                                resp_d.answer_outcome
                                if grp == "D"
                                else (resp_e.answer_outcome if grp == "E" else "answered")
                            )
                        )
                    ),
                    cited_claims_count=sum(1 for c in ret_claims if c.cited_evidence_ids),
                    valid_citations_count=valid_cits,
                    total_citations_count=len(cits),
                    gold_evidence_retrieved_at_1=_compute_recall_at_k(hits_used, ann, 1),
                    gold_evidence_retrieved_at_3=_compute_recall_at_k(hits_used, ann, 3),
                    gold_evidence_retrieved_at_5=_compute_recall_at_k(hits_used, ann, 5),
                    first_gold_rank=_first_gold_rank(hits_used, ann),
                    retrieval_ms=round(ret_ms, 3),
                    generation_ms=round(gen_ms, 3),
                    verification_ms=round(ver_ms, 3),
                    recovery_ms=round(rec_ms, 3),
                    total_ms=round(total_ms, 3),
                    recovery_attempted=rec_att,
                    recovery_executed=rec_att,
                    recovery_succeeded=rec_suc,
                    recovery_ground_truth_correct=False,
                    recovery_ground_truth_judged=False,
                    provenance=prov,
                )
                incremental_ms = round(total_ms, 3)
                standalone_eq_ms = round(ret_ms + gen_ms + ver_ms + rec_ms, 3)
                claims_snap = [
                    {
                        "claim_id": cl.claim_id,
                        "claim_text": cl.claim_text,
                        "cited_evidence_ids": list(cl.cited_evidence_ids),
                    }
                    for cl in ret_claims
                ]
                cits_snap = []
                for c in cits:
                    ev = getattr(c, "evidence", None)
                    cits_snap.append(
                        {
                            "citation_index": getattr(c, "citation_index", None),
                            "claim_id": getattr(c, "claim_id", None),
                            "evidence_id": (
                                ev.evidence_id
                                if ev is not None
                                else getattr(c, "evidence_id", None)
                            ),
                            "document_id": getattr(ev, "document_id", None) if ev else None,
                            "page_number": getattr(ev, "page_number", None) if ev else None,
                        }
                    )
                pred_payload = {
                    "run_key": run_key,
                    "answer_text": ans_text,
                    "cold_start": is_cold,
                    "incremental_ms": incremental_ms,
                    "standalone_equivalent_ms": standalone_eq_ms,
                    "process_rss_mib": _sample_process_rss_mib(),
                    "gpu_vram_mib": _sample_gpu_vram_mib(),
                    "claims": claims_snap,
                    "citations": cits_snap,
                    "result": res_rec.model_dump(mode="json"),
                }
                if grp in {"C", "D"} and hasattr(adapters.verifier, "_nli"):
                    hits_map = {h.evidence.evidence_id: h.evidence for h in hits_used}
                    src_claims = (shared_claims or []) if grp == "C" else ret_claims
                    pairs: list[tuple[str, str]] = []
                    pair_meta: list[tuple[str, str]] = []
                    for cl in src_claims:
                        for ev_id in cl.cited_evidence_ids:
                            ev_obj = hits_map.get(ev_id)
                            if ev_obj is not None:
                                pairs.append((ev_obj.original_text, cl.claim_text))
                                pair_meta.append((cl.claim_id, ev_id))
                    if pairs:
                        raw_scores = adapters.verifier._nli.score_batch(pairs)
                        for (cid, eid), sc_obj in zip(pair_meta, raw_scores, strict=False):
                            ent_p = float(getattr(sc_obj, "entailment_prob", getattr(sc_obj, "entailment", 0.0)))
                            con_p = float(getattr(sc_obj, "contradiction_prob", getattr(sc_obj, "contradiction", 0.0)))
                            neu_p = float(getattr(sc_obj, "neutral_prob", getattr(sc_obj, "neutral", 0.0)))
                            _append_jsonl(
                                nli_raw_path,
                                {
                                    "run_key": run_key,
                                    "question_id": ann.question_id,
                                    "experiment_group": grp,
                                    "claim_id": cid,
                                    "evidence_id": eid,
                                    "entailment": round(ent_p, 6),
                                    "contradiction": round(con_p, 6),
                                    "neutral": round(neu_p, 6),
                                    "margin": round(ent_p - con_p, 6),
                                },
                            )
                _append_jsonl(pred_path, pred_payload)
                completed_set.add(run_key)
                failed_set.discard(run_key)
                state["cold_start_done"] = True
            except Exception as exc:  # noqa: BLE001 — isolate per-question execution failures
                _append_jsonl(
                    err_path,
                    {
                        "run_key": run_key,
                        "question_id": ann.question_id,
                        "experiment_group": grp,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    },
                )
                failed_set.add(run_key)

            state["completed_keys"] = sorted(completed_set)
            state["failed_keys"] = sorted(failed_set)
            _atomic_write_json(state_path, state)

    return export_experiment_outputs(out_dir)


def export_experiment_outputs(out_dir: Path) -> dict[str, Any]:
    """Compute metrics and write CSV/JSON summaries from persisted predictions.jsonl."""
    pred_path = out_dir / "predictions.jsonl"
    records: list[ExperimentResultRecord] = []
    perf_rows: list[dict[str, Any]] = []
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            records.append(ExperimentResultRecord.model_validate(obj["result"]))
            perf_rows.append(
                {
                    "run_key": obj["run_key"],
                    "cold_start": obj["cold_start"],
                    "process_rss_mib": obj["process_rss_mib"],
                    "gpu_vram_mib": obj["gpu_vram_mib"],
                    "incremental_ms": obj.get("incremental_ms", obj["result"]["total_ms"]),
                    "standalone_equivalent_ms": obj.get(
                        "standalone_equivalent_ms", obj["result"]["total_ms"]
                    ),
                    "total_ms": obj["result"]["total_ms"],
                }
            )

    by_group: dict[str, list[ExperimentResultRecord]] = {}
    for r in records:
        by_group.setdefault(r.experiment_group, []).append(r)

    metrics_out: dict[str, Any] = {
        "note": (
            "Judgment-dependent metrics (answer_correctness, semantic_citation_support, "
            "recovery_success_rate) remain None until independent human/rubric judgments exist."
        ),
        "groups": {},
    }
    cfg_rows: list[dict[str, Any]] = []
    for grp, grp_recs in sorted(by_group.items()):
        ret_m = compute_retrieval_metrics(grp_recs)
        abs_m = compute_abstention_metrics(grp_recs)
        cit_m = compute_citation_and_answer_metrics(grp_recs)
        rec_m = compute_recovery_metrics(grp_recs)
        metrics_out["groups"][grp] = {
            "n_queries": len(grp_recs),
            "retrieval": ret_m,
            "abstention": abs_m,
            "citations_and_answers": cit_m,
            "recovery": rec_m,
        }
        cfg_rows.append(
            {
                "experiment_group": grp,
                "n_queries": len(grp_recs),
                "evidence_recall_at_5": ret_m["evidence_recall_at_5"],
                "mrr": ret_m["mrr"],
                "answer_coverage": abs_m["answer_coverage"],
                "abstention_recall": abs_m["abstention_recall"],
                "false_abstention_rate": abs_m["false_abstention_rate"],
                "citation_reference_validity": cit_m["citation_reference_validity"],
                "mean_retrieval_ms": ret_m["mean_retrieval_ms"],
            }
        )

    _atomic_write_json(out_dir / "metrics.json", metrics_out)

    # Export per_question_results.csv, configuration_summary.csv, performance_summary.csv
    pq_fields = [
        "experiment_id",
        "experiment_group",
        "question_id",
        "split",
        "abstained",
        "expected_abstention",
        "retained_claims_count",
        "valid_citations_count",
        "total_citations_count",
        "retrieval_ms",
        "generation_ms",
        "verification_ms",
        "recovery_ms",
        "total_ms",
    ]
    with (out_dir / "per_question_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pq_fields)
        w.writeheader()
        for r in records:
            d = r.model_dump(mode="json")
            w.writerow({k: d[k] for k in pq_fields})

    cfg_fields = list(cfg_rows[0].keys()) if cfg_rows else ["experiment_group", "n_queries"]
    with (out_dir / "configuration_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cfg_fields)
        w.writeheader()
        w.writerows(cfg_rows)

    perf_fields = [
        "run_key",
        "cold_start",
        "process_rss_mib",
        "gpu_vram_mib",
        "incremental_ms",
        "standalone_equivalent_ms",
        "total_ms",
    ]
    with (out_dir / "performance_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=perf_fields)
        w.writeheader()
        w.writerows(perf_rows)

    return metrics_out
