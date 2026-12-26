"""Lightweight tests for AuthorizedQAIntelligenceAdapter and lifespan wiring (Stage 2E-1)."""

from __future__ import annotations

import asyncio
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.dependencies import get_app_settings, get_session_store
from backend.app.core.errors import PlatformError, ProviderUnavailableError, ValidationPlatformError
from backend.app.core.session import LocalSessionStore
from backend.app.database.session import get_sqlite_session_factory
from backend.app.main import create_app
from backend.app.models.document import DocumentRecord
from backend.app.models.workspace import WorkspaceRecord
from backend.app.repositories.extraction_repository import SQLiteExtractionRepository
from backend.app.schemas.contracts import (
    AnswerResponse,
    CitationReference,
    EvidenceReference,
    GeneratedClaim,
    LatencyMs,
    ModelMetadata,
    QuestionRequest,
    VerificationResult,
)
from backend.app.schemas.extraction import PersistedPageExtraction, PersistedTextChunk
from backend.app.services.authorized_qa_adapter import AuthorizedQAIntelligenceAdapter
from backend.app.services.index_manager import (
    AuthorizedRetrievalScope,
    WorkspaceIndexManager,
    WorkspaceIndexSnapshot,
)
from intelligence.pipeline.errors import (
    ContractValidationError as IntelligenceContractValidationError,
)
from intelligence.pipeline.errors import (
    InvalidEvidenceReferenceError as IntelligenceInvalidEvidenceError,
)
from intelligence.pipeline.errors import (
    ProviderUnavailableError as IntelligenceProviderUnavailableError,
)


class _FakeStore:
    def __init__(self, count: int) -> None:
        self.count = count


class _FakeBackend:
    def is_available(self) -> bool:
        return True

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def build_stores(self, workspace_id: str, chunks, vectors):
        return _FakeStore(len(chunks)), _FakeStore(len(chunks))


class _FakeQARunner:
    provider_name = "fake_qa_runner"
    is_mock = True

    def __init__(
        self,
        *,
        available: bool = True,
        response: Any = None,
        error: Exception | None = None,
    ) -> None:
        self.available = available
        self.response = response
        self.error = error
        self.calls: list[tuple[QuestionRequest, AuthorizedRetrievalScope, WorkspaceIndexSnapshot]] = []

    def is_available(self) -> bool:
        return self.available

    def answer_question_authorized(
        self,
        request: QuestionRequest,
        *,
        authorization_scope: AuthorizedRetrievalScope,
        snapshot: WorkspaceIndexSnapshot,
    ) -> AnswerResponse:
        self.calls.append((request, authorization_scope, snapshot))
        if self.error is not None:
            raise self.error
        return self.response


def _seed_ws_and_doc(tmp_path: Path, ws_id: str = "ws_qa_test_01", doc_id: str = "doc_qa_1", version: int = 1):
    db_path = str(tmp_path / f"qa_{uuid.uuid4().hex[:8]}.db")
    factory = get_sqlite_session_factory(db_path)
    repo = SQLiteExtractionRepository(factory)
    now = datetime.now(UTC)
    with factory() as session:
        if session.get(WorkspaceRecord, ws_id) is None:
            session.add(
                WorkspaceRecord(
                    workspace_id=ws_id,
                    name=ws_id,
                    privacy_mode="local_private",
                    created_at=now,
                    updated_at=now,
                )
            )
            session.flush()
        session.add(
            DocumentRecord(
                document_id=doc_id,
                document_version=version,
                workspace_id=ws_id,
                original_filename=f"{doc_id}.pdf",
                stored_filename=f"{doc_id}_v{version}.pdf",
                mime_type="application/pdf",
                sha256="b" * 64,
                file_size_bytes=128,
                page_count=1,
                processing_state="ready",
                created_at=now,
                updated_at=now,
            )
        )
        session.commit()
    repo.save_extraction_atomically(
        workspace_id=ws_id,
        document_id=doc_id,
        document_version=version,
        pages=[
            PersistedPageExtraction(
                document_id=doc_id,
                document_version=version,
                page_number=1,
                raw_text="Verified fact.",
                normalized_text="Verified fact.",
                extractor_name="fake",
                extractor_version="1.0",
                is_empty_text=False,
                suspected_scanned=False,
                char_count=14,
            )
        ],
        chunks=[
            PersistedTextChunk(
                chunk_id=f"chk_{doc_id}_v{version}_p1_0",
                document_id=doc_id,
                document_version=version,
                page_number=1,
                chunk_index=0,
                text="Verified fact.",
                token_count=2,
                tokenizer_id="fake",
                chunking_config_id="cfg",
                char_start=0,
                char_end=14,
            )
        ],
    )
    return factory, repo


def _valid_answer(ws_id: str, doc_id: str, doc_version: int = 1) -> AnswerResponse:
    ev_id = f"ev_{doc_id}_v{doc_version}_p1_0"
    return AnswerResponse(
        query_id="q_1",
        workspace_id=ws_id,
        privacy_mode="local_private",
        answer_outcome="answered",
        abstained=False,
        answer_text="Verified fact.",
        retained_claims=[
            GeneratedClaim(claim_id="c1", claim_text="Verified fact.", cited_evidence_ids=[ev_id])
        ],
        verifications=[
            VerificationResult(
                claim_id="c1",
                state="supported",
                evidence_ids_valid=True,
                checked_evidence_ids=[ev_id],
                verifier_model_id="nli-fake",
                verification_latency_ms=1.0,
                verifier_failed=False,
            )
        ],
        citations=[
            CitationReference(
                citation_index=1,
                claim_id="c1",
                evidence=EvidenceReference(
                    evidence_id=ev_id,
                    document_id=doc_id,
                    document_version=doc_version,
                    chunk_id=f"chk_{doc_id}_v{doc_version}_p1_0",
                    page_number=1,
                    original_text="Verified fact.",
                ),
            )
        ],
        model_metadata=ModelMetadata(
            generator_model_id="gen-fake",
            verifier_model_id="nli-fake",
            embedding_model_id="emb-fake",
            prompt_version="v1",
        ),
        latency_ms=LatencyMs(retrieval_ms=1.0, generation_ms=1.0, verification_ms=1.0, total_ms=3.0),
    )


def test_no_heavyweight_imports_in_stage_2e1() -> None:
    for pkg in ("torch", "faiss", "sentence_transformers", "rank_bm25"):
        assert pkg not in sys.modules


def test_missing_runner_missing_snapshot_and_empty_scope(tmp_path: Path) -> None:
    async def _run() -> None:
        ws_id = "ws_qa_test_01"
        factory, repo = _seed_ws_and_doc(tmp_path, ws_id=ws_id, doc_id="doc_qa_1")
        mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeBackend())
        req = QuestionRequest(query_id="q_1", workspace_id=ws_id, privacy_mode="local_private", question_text="What?")

        # 1. Missing QA runner -> retryable 503.
        adapter_no_runner = AuthorizedQAIntelligenceAdapter(mgr, qa_runner=None)
        with pytest.raises(ProviderUnavailableError) as r_exc:
            await adapter_no_runner.answer_question(req)
        assert r_exc.value.status_code == 503
        assert r_exc.value.retryable is True

        # 2. Missing snapshot -> retryable 503.
        runner = _FakeQARunner(response=_valid_answer(ws_id, "doc_qa_1"))
        adapter = AuthorizedQAIntelligenceAdapter(mgr, qa_runner=runner)
        with pytest.raises(ProviderUnavailableError) as s_exc:
            await adapter.answer_question(req)
        assert s_exc.value.status_code == 503
        assert s_exc.value.error_code == "INDEX_UNAVAILABLE"
        assert s_exc.value.retryable is True
        assert runner.calls == []

        # 3. Empty authorized scope -> honest abstention without invoking runner.
        mgr.rebuild_workspace(ws_id)
        mgr.invalidate_document(ws_id, "doc_qa_1")
        abstained = await adapter.answer_question(req)
        assert abstained.abstained is True
        assert abstained.answer_outcome == "abstained"
        assert abstained.abstention_reason == "no_relevant_evidence"
        assert runner.calls == []

    asyncio.run(_run())


def test_scope_narrowing_citation_validation_and_error_mapping(tmp_path: Path) -> None:
    async def _run() -> None:
        ws_id = "ws_qa_test_02"
        factory, repo = _seed_ws_and_doc(tmp_path, ws_id=ws_id, doc_id="doc_ok")
        mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeBackend())
        mgr.rebuild_workspace(ws_id)

        # Cross-workspace / deleted doc ID cannot expand scope.
        runner = _FakeQARunner(response=_valid_answer(ws_id, "doc_ok", doc_version=1))
        adapter = AuthorizedQAIntelligenceAdapter(mgr, qa_runner=runner)
        req = QuestionRequest(
            query_id="q_1",
            workspace_id=ws_id,
            privacy_mode="local_private",
            question_text="Fact?",
            document_ids=["doc_ok", "doc_foreign"],
        )
        ok_res = await adapter.answer_question(req)
        assert ok_res.answer_outcome == "answered"
        assert runner.calls[0][1].authorized_document_ids == frozenset({"doc_ok"})

        # Unauthorized returned citation -> 403.
        runner.response = _valid_answer(ws_id, "doc_foreign", doc_version=1)
        with pytest.raises(PlatformError) as u_exc:
            await adapter.answer_question(req)
        assert u_exc.value.status_code == 403
        assert u_exc.value.error_code == "UNAUTHORIZED_EVIDENCE_REFERENCE"

        # Wrong citation version -> 403.
        runner.response = _valid_answer(ws_id, "doc_ok", doc_version=2)
        with pytest.raises(PlatformError) as v_exc:
            await adapter.answer_question(req)
        assert v_exc.value.status_code == 403
        assert v_exc.value.error_code == "UNAUTHORIZED_EVIDENCE_REFERENCE"

        # Intelligence error translations.
        runner.response = None
        runner.error = IntelligenceInvalidEvidenceError("bad ref")
        with pytest.raises(PlatformError) as ie_exc:
            await adapter.answer_question(req)
        assert ie_exc.value.status_code == 403

        runner.error = IntelligenceContractValidationError("bad contract")
        with pytest.raises(ValidationPlatformError) as cv_exc:
            await adapter.answer_question(req)
        assert cv_exc.value.status_code == 422

        runner.error = IntelligenceProviderUnavailableError("ollama", "down")
        with pytest.raises(ProviderUnavailableError) as pu_exc:
            await adapter.answer_question(req)
        assert pu_exc.value.status_code == 503
        assert pu_exc.value.retryable is True

        runner.error = RuntimeError("C:\\secret\\internal boom")
        with pytest.raises(PlatformError) as un_exc:
            await adapter.answer_question(req)
        assert un_exc.value.status_code == 500
        assert "secret" not in un_exc.value.message

    asyncio.run(_run())


def test_lifespan_wires_index_manager_without_eager_rebuild_and_clears_on_shutdown(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "life.db")
    storage_dir = str(tmp_path / "storage")
    store = LocalSessionStore()
    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: Settings(
        app_env="test",
        local_sqlite_path=db_path,
        local_storage_dir=storage_dir,
        intelligence_provider_mode="intelligence_package",
    )
    app.dependency_overrides[get_session_store] = lambda: store

    with TestClient(app) as client:
        mgr = app.state.index_manager
        runner = app.state.job_runner
        assert mgr is not None
        assert runner._index_manager is mgr
        assert mgr.is_available() is False
        assert mgr._snapshots == {}

        # Status honestly reports index_manager & qa_runner unavailable.
        status_body = client.get("/api/v1/status").json()
        assert status_body["capabilities"]["index_manager"] == {
            "implemented": False,
            "status": "backend_unconfigured",
        }
        assert status_body["capabilities"]["qa_runner"] == {
            "implemented": False,
            "status": "unavailable",
        }

        # Conversation submission with unavailable QA runner still returns qa_available=False.
        tok = client.post("/api/v1/auth/local-session").json()["token"]
        headers = {"Authorization": f"Bearer {tok}"}
        ws_id = client.post("/api/v1/workspaces", headers=headers, json={"name": "Life WS"}).json()[
            "workspace_id"
        ]
        conv_id = client.post(
            f"/api/v1/workspaces/{ws_id}/conversations", headers=headers, json={"title": "Q"}
        ).json()["conversation_id"]
        msg = client.post(
            f"/api/v1/workspaces/{ws_id}/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "Hello?"},
        )
        assert msg.status_code == 201
        assert msg.json()["qa_available"] is False

    # Shutdown clears manager snapshots.
    assert app.state.index_manager._snapshots == {}


def test_workspace_mismatch_invalid_object_immutability_empty_ws_and_shared_di(
    tmp_path: Path,
) -> None:
    """Hardening tests for M1, L1, and L2."""

    async def _run() -> None:
        ws_id = "ws_qa_harden_01"
        factory, repo = _seed_ws_and_doc(tmp_path, ws_id=ws_id, doc_id="doc_h1")
        mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeBackend())
        mgr.rebuild_workspace(ws_id)
        req = QuestionRequest(
            query_id="q_h1",
            workspace_id=ws_id,
            privacy_mode="local_private",
            question_text="Fact?",
        )

        # 1. Returned AnswerResponse.workspace_id mismatch -> 403.
        runner = _FakeQARunner(response=_valid_answer("ws_other_99", "doc_h1", doc_version=1))
        adapter = AuthorizedQAIntelligenceAdapter(mgr, qa_runner=runner)
        with pytest.raises(PlatformError) as wm_exc:
            await adapter.answer_question(req)
        assert wm_exc.value.status_code == 403
        assert wm_exc.value.error_code == "UNAUTHORIZED_EVIDENCE_REFERENCE"

        # 2. QA runner returns non-AnswerResponse object -> 422.
        runner.response = {"not": "an AnswerResponse"}
        with pytest.raises(ValidationPlatformError) as nr_exc:
            await adapter.answer_question(req)
        assert nr_exc.value.status_code == 422
        assert nr_exc.value.error_code == "CONTRACT_VALIDATION_FAILED"

        # 3. snapshot.document_versions is immutable (MappingProxyType).
        snap = mgr.get_snapshot(ws_id)
        assert snap is not None
        with pytest.raises(TypeError):
            snap.document_versions["doc_injected"] = 1  # type: ignore[index]
        assert "doc_injected" not in snap.document_versions

        # 4. Empty workspace (zero ready docs, no snapshot) -> abstention without runner call.
        ws_empty = "ws_qa_empty_01"
        now = datetime.now(UTC)
        with factory() as session:
            session.add(
                WorkspaceRecord(
                    workspace_id=ws_empty,
                    name=ws_empty,
                    privacy_mode="local_private",
                    created_at=now,
                    updated_at=now,
                )
            )
            session.commit()
        empty_runner = _FakeQARunner(response=None)
        empty_adapter = AuthorizedQAIntelligenceAdapter(mgr, qa_runner=empty_runner)
        empty_req = QuestionRequest(
            query_id="q_e1",
            workspace_id=ws_empty,
            privacy_mode="local_private",
            question_text="Anything?",
        )
        abstained = await empty_adapter.answer_question(empty_req)
        assert abstained.abstained is True
        assert abstained.abstention_reason == "no_relevant_evidence"
        assert empty_runner.calls == []

        # 5. Ready documents with missing snapshot -> retryable 503 INDEX_UNAVAILABLE.
        mgr.invalidate_workspace(ws_id)
        with pytest.raises(ProviderUnavailableError) as ms_exc:
            await adapter.answer_question(req)
        assert ms_exc.value.status_code == 503
        assert ms_exc.value.error_code == "INDEX_UNAVAILABLE"
        assert ms_exc.value.retryable is True

    asyncio.run(_run())

    # 6. get_document_service() and LocalBackgroundJobRunner share exact app.state.index_manager.
    from starlette.requests import Request as StarletteRequest

    from backend.app.core.dependencies import get_document_service

    db_path = str(tmp_path / "shared_di.db")
    storage_dir = str(tmp_path / "shared_di_storage")
    settings = Settings(app_env="test", local_sqlite_path=db_path, local_storage_dir=storage_dir)
    app = create_app()
    with TestClient(app):
        fake_req = StarletteRequest(scope={"type": "http", "app": app, "headers": []})
        doc_svc = get_document_service(fake_req, settings)
        assert doc_svc._index_manager is app.state.index_manager
        assert app.state.job_runner._index_manager is app.state.index_manager
