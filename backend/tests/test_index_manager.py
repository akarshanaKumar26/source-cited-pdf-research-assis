"""Lightweight unit & concurrency tests for WorkspaceIndexManager (Stage 2B)."""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from backend.app.core.errors import (
    ConflictPlatformError,
    NotFoundPlatformError,
    PlatformError,
    PrivacyBoundaryError,
    ProviderUnavailableError,
    ValidationPlatformError,
)
from backend.app.database.session import get_sqlite_session_factory
from backend.app.models.document import DocumentRecord
from backend.app.models.workspace import WorkspaceRecord
from backend.app.repositories.extraction_repository import SQLiteExtractionRepository
from backend.app.schemas.extraction import PersistedPageExtraction, PersistedTextChunk
from backend.app.services.index_manager import WorkspaceIndexManager


class _FakeStore:
    def __init__(self, workspace_id: str, chunk_ids: list[str]) -> None:
        self.workspace_id = workspace_id
        self.chunk_ids = list(chunk_ids)
        self.count = len(chunk_ids)


class _FakeBackend:
    def __init__(
        self,
        *,
        available: bool = True,
        dim: int = 4,
        fail_embed: Exception | None = None,
        fail_build: Exception | None = None,
        bad_vector_count: bool = False,
        bad_store_count: bool = False,
        on_embed_hook: Any = None,
    ) -> None:
        self.available = available
        self.dim = dim
        self.fail_embed = fail_embed
        self.fail_build = fail_build
        self.bad_vector_count = bad_vector_count
        self.bad_store_count = bad_store_count
        self.on_embed_hook = on_embed_hook
        self.build_calls = 0

    def is_available(self) -> bool:
        return self.available

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self.on_embed_hook is not None:
            self.on_embed_hook()
        if self.fail_embed is not None:
            raise self.fail_embed
        vecs = [[float(i + 1)] * self.dim for i in range(len(texts))]
        if self.bad_vector_count and vecs:
            return vecs[:-1]
        return vecs

    def build_stores(
        self,
        workspace_id: str,
        chunks: list[PersistedTextChunk],
        vectors: list[list[float]],
    ) -> tuple[_FakeStore, _FakeStore]:
        self.build_calls += 1
        if self.fail_build is not None:
            raise self.fail_build
        ids = [c.chunk_id for c in chunks]
        faiss = _FakeStore(workspace_id, ids[:-1] if self.bad_store_count and ids else ids)
        bm25 = _FakeStore(workspace_id, ids)
        return faiss, bm25


def _setup_db(tmp_path: Path):
    db_path = str(tmp_path / "idx.db")
    factory = get_sqlite_session_factory(db_path)
    repo = SQLiteExtractionRepository(factory)
    return factory, repo


def _seed_workspace(factory, ws_id: str, *, privacy_mode: str = "local_private") -> None:
    now = datetime.now(UTC)
    with factory() as session:
        session.add(
            WorkspaceRecord(
                workspace_id=ws_id,
                name=ws_id,
                privacy_mode=privacy_mode,
                created_at=now,
                updated_at=now,
            )
        )
        session.commit()


def _seed_doc_and_chunk(
    factory,
    repo: SQLiteExtractionRepository,
    ws_id: str,
    doc_id: str,
    *,
    version: int = 1,
    state: str = "ready",
) -> None:
    now = datetime.now(UTC)
    with factory() as session:
        session.add(
            DocumentRecord(
                document_id=doc_id,
                document_version=version,
                workspace_id=ws_id,
                original_filename=f"{doc_id}.pdf",
                stored_filename=f"{doc_id}_v{version}.pdf",
                mime_type="application/pdf",
                sha256="a" * 64,
                file_size_bytes=128,
                page_count=1,
                processing_state=state,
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
                raw_text=f"text for {doc_id} v{version}",
                normalized_text=f"text for {doc_id} v{version}",
                extractor_name="fake",
                extractor_version="1.0",
                is_empty_text=False,
                suspected_scanned=False,
                char_count=16,
            )
        ],
        chunks=[
            PersistedTextChunk(
                chunk_id=f"chk_{doc_id}_v{version}_p1_0",
                document_id=doc_id,
                document_version=version,
                page_number=1,
                chunk_index=0,
                text=f"text for {doc_id} v{version}",
                token_count=4,
                tokenizer_id="fake-tok",
                chunking_config_id="cfg",
                char_start=0,
                char_end=16,
            )
        ],
    )


def test_no_heavyweight_imports_on_module_load() -> None:
    """Lightweight CI must never pull in torch, faiss, sentence_transformers, or rank_bm25."""
    for pkg in ("torch", "faiss", "sentence_transformers", "rank_bm25"):
        assert pkg not in sys.modules


def test_build_atomic_publication_and_failed_build_preserves_snapshot(tmp_path: Path) -> None:
    factory, repo = _setup_db(tmp_path)
    ws = "ws_index_test_01"
    _seed_workspace(factory, ws)
    _seed_doc_and_chunk(factory, repo, ws, "doc_a")

    backend = _FakeBackend()
    mgr = WorkspaceIndexManager(factory, repo, backend_factory=backend)

    snap1 = mgr.rebuild_workspace(ws)
    assert snap1.workspace_id == ws
    assert snap1.generation == 1
    assert snap1.document_versions == {"doc_a": 1}
    assert snap1.chunk_count == 1
    assert mgr.is_document_indexed(ws, "doc_a", 1)

    # Failed embed preserves previous valid snapshot.
    backend.fail_embed = RuntimeError("C:\\secret\\model crash")
    with pytest.raises(PlatformError) as exc:
        mgr.rebuild_workspace(ws)
    assert exc.value.error_code == "INDEX_BUILD_FAILED"
    assert "secret" not in exc.value.message
    assert mgr.get_snapshot(ws) is snap1

    # Vector count mismatch never publishes partial snapshot.
    backend.fail_embed = None
    backend.bad_vector_count = True
    with pytest.raises(ValidationPlatformError) as v_exc:
        mgr.rebuild_workspace(ws)
    assert v_exc.value.error_code == "INDEX_VALIDATION_FAILED"
    assert mgr.get_snapshot(ws) is snap1

    # Store count mismatch never publishes partial snapshot.
    backend.bad_vector_count = False
    backend.bad_store_count = True
    with pytest.raises(ValidationPlatformError):
        mgr.rebuild_workspace(ws)
    assert mgr.get_snapshot(ws) is snap1


def test_invalidation_excludes_only_deleted_doc_and_version_replacement(tmp_path: Path) -> None:
    factory, repo = _setup_db(tmp_path)
    ws = "ws_index_test_02"
    _seed_workspace(factory, ws)
    _seed_doc_and_chunk(factory, repo, ws, "doc_1", version=1)
    _seed_doc_and_chunk(factory, repo, ws, "doc_2", version=1)

    mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeBackend())
    mgr.rebuild_workspace(ws)

    # Invalidating doc_1 immediately excludes doc_1 while doc_2 stays eligible.
    mgr.invalidate_document(ws, "doc_1")
    scope = mgr.build_authorization_scope(ws)
    assert scope.authorized_document_ids == frozenset({"doc_2"})
    assert scope.expected_document_versions == {"doc_2": 1}

    # Client requesting deleted doc_1 cannot expand scope.
    narrowed = mgr.build_authorization_scope(ws, requested_document_ids=["doc_1", "doc_2"])
    assert narrowed.authorized_document_ids == frozenset({"doc_2"})

    # Version replacement in SQLite immediately excludes stale v1 snapshot entry for doc_2.
    with factory() as session:
        doc2 = session.get(DocumentRecord, "doc_2")
        assert doc2 is not None
        doc2.document_version = 2
        session.commit()
    scope_after_bump = mgr.build_authorization_scope(ws)
    assert scope_after_bump.authorized_document_ids == frozenset()


def test_invalidation_during_inflight_rebuild_discards_stale_snapshot(tmp_path: Path) -> None:
    factory, repo = _setup_db(tmp_path)
    ws = "ws_index_test_03"
    _seed_workspace(factory, ws)
    _seed_doc_and_chunk(factory, repo, ws, "doc_race")

    entered = threading.Event()
    proceed = threading.Event()

    def _hook() -> None:
        entered.set()
        proceed.wait(timeout=5.0)

    mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeBackend(on_embed_hook=_hook))

    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(mgr.rebuild_workspace, ws)
        assert entered.wait(timeout=5.0)
        mgr.invalidate_document(ws, "doc_race")
        proceed.set()
        with pytest.raises(ConflictPlatformError) as exc:
            future.result()

    assert exc.value.error_code == "INDEX_BUILD_STALE"
    assert mgr.get_snapshot(ws) is None
    assert mgr.build_authorization_scope(ws).authorized_document_ids == frozenset()


def test_restart_does_not_trust_persisted_ready_and_workspace_isolation(tmp_path: Path) -> None:
    factory, repo = _setup_db(tmp_path)
    ws1, ws2, cloud_ws = "ws_restart_01", "ws_restart_02", "ws_cloud_01"
    _seed_workspace(factory, ws1)
    _seed_workspace(factory, ws2)
    _seed_workspace(factory, cloud_ws, privacy_mode="cloud_synced")
    _seed_doc_and_chunk(factory, repo, ws1, "doc_ws1")
    _seed_doc_and_chunk(factory, repo, ws2, "doc_ws2")

    # Fresh manager (simulates restart): persisted 'ready' doc is NOT retrievable.
    mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeBackend())
    assert mgr.get_snapshot(ws1) is None
    assert mgr.build_authorization_scope(ws1).authorized_document_ids == frozenset()

    # Rebuilding ws1 leaves ws2 unindexed and isolated.
    mgr.rebuild_workspace(ws1)
    assert mgr.build_authorization_scope(ws1).authorized_document_ids == frozenset({"doc_ws1"})
    assert mgr.build_authorization_scope(ws2).authorized_document_ids == frozenset()

    # Unauthorized / cloud workspaces rejected.
    with pytest.raises(NotFoundPlatformError):
        mgr.build_authorization_scope("ws_missing_01")
    with pytest.raises(PrivacyBoundaryError):
        mgr.build_authorization_scope(cloud_ws)
    with pytest.raises(PrivacyBoundaryError):
        mgr.rebuild_workspace(cloud_ws)


def test_concurrent_rebuild_empty_workspace_and_unavailable_backend(tmp_path: Path) -> None:
    factory, repo = _setup_db(tmp_path)
    ws = "ws_empty_01"
    _seed_workspace(factory, ws)

    # Unavailable backend fails honestly with INDEXING_NOT_CONFIGURED.
    no_backend_mgr = WorkspaceIndexManager(factory, repo, backend_factory=None)
    assert not no_backend_mgr.is_available()
    with pytest.raises(ProviderUnavailableError) as exc:
        no_backend_mgr.rebuild_workspace(ws)
    assert exc.value.error_code == "INDEXING_NOT_CONFIGURED"

    # Empty workspace builds cleanly with zero chunks.
    mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeBackend())
    snap = mgr.rebuild_workspace(ws)
    assert snap.chunk_count == 0
    assert snap.document_versions == {}

    # Concurrent rebuilds on the same workspace serialize cleanly.
    _seed_doc_and_chunk(factory, repo, ws, "doc_conc")
    with ThreadPoolExecutor(max_workers=4) as pool:
        snaps = list(pool.map(lambda _: mgr.rebuild_workspace(ws), range(4)))
    gens = sorted(s.generation for s in snaps)
    assert gens == [2, 3, 4, 5]
    assert mgr.get_snapshot(ws) is not None
    assert mgr.build_authorization_scope(ws).authorized_document_ids == frozenset({"doc_conc"})


def test_invalidation_then_rebuild_same_document_id_clears_safely(tmp_path: Path) -> None:
    """Invalidating then rebuilding the same document_id clears invalidation safely."""
    factory, repo = _setup_db(tmp_path)
    ws = "ws_reinv_01"
    _seed_workspace(factory, ws)
    _seed_doc_and_chunk(factory, repo, ws, "doc_same", version=1)

    mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeBackend())
    snap1 = mgr.rebuild_workspace(ws)
    assert mgr.build_authorization_scope(ws).authorized_document_ids == frozenset({"doc_same"})

    mgr.invalidate_document(ws, "doc_same")
    assert mgr.build_authorization_scope(ws).authorized_document_ids == frozenset()

    snap2 = mgr.rebuild_workspace(ws)
    assert snap2.generation > snap1.generation
    assert mgr.build_authorization_scope(ws).authorized_document_ids == frozenset({"doc_same"})
    assert mgr.is_document_indexed(ws, "doc_same", 1)


def test_sqlite_version_change_mid_rebuild_rejects_stale_publication(tmp_path: Path) -> None:
    """SQLite eligibility recheck rejects stale build even without explicit invalidation."""
    factory, repo = _setup_db(tmp_path)
    ws = "ws_ver_race_01"
    _seed_workspace(factory, ws)
    _seed_doc_and_chunk(factory, repo, ws, "doc_v", version=1)

    def _bump_version() -> None:
        with factory() as session:
            doc = session.get(DocumentRecord, "doc_v")
            assert doc is not None
            doc.document_version = 2
            session.commit()

    mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeBackend(on_embed_hook=_bump_version))
    with pytest.raises(ConflictPlatformError) as exc:
        mgr.rebuild_workspace(ws)
    assert exc.value.error_code == "INDEX_BUILD_STALE"
    assert mgr.get_snapshot(ws) is None


def test_build_stores_failure_preserves_previous_snapshot_and_sanitizes(tmp_path: Path) -> None:
    """Failure inside build_stores() after embedding preserves old snapshot and hides paths."""
    factory, repo = _setup_db(tmp_path)
    ws = "ws_store_fail_01"
    _seed_workspace(factory, ws)
    _seed_doc_and_chunk(factory, repo, ws, "doc_ok")

    backend = _FakeBackend()
    mgr = WorkspaceIndexManager(factory, repo, backend_factory=backend)
    snap1 = mgr.rebuild_workspace(ws)

    backend.fail_build = RuntimeError("C:\\internal\\faiss_error.idx boom")
    with pytest.raises(PlatformError) as exc:
        mgr.rebuild_workspace(ws)
    assert exc.value.error_code == "INDEX_BUILD_FAILED"
    assert "internal" not in exc.value.message
    assert "faiss_error" not in exc.value.message
    assert mgr.get_snapshot(ws) is snap1


def test_include_document_version_mismatch_and_cross_workspace(tmp_path: Path) -> None:
    """include_document rejects mismatched version (409) and cross-workspace doc (404)."""
    factory, repo = _setup_db(tmp_path)
    ws1, ws2 = "ws_include_01", "ws_include_02"
    _seed_workspace(factory, ws1)
    _seed_workspace(factory, ws2)
    _seed_doc_and_chunk(factory, repo, ws1, "doc_ws1_only", version=1, state="processing")

    with pytest.raises(ConflictPlatformError) as ver_exc:
        repo.list_workspace_ready_chunks(ws1, include_document=("doc_ws1_only", 2))
    assert ver_exc.value.error_code == "DOCUMENT_VERSION_MISMATCH"

    with pytest.raises(NotFoundPlatformError) as cross_exc:
        repo.list_workspace_ready_chunks(ws2, include_document=("doc_ws1_only", 1))
    assert cross_exc.value.error_code == "DOCUMENT_NOT_FOUND"


def test_authorization_scope_fails_closed_on_sqlite_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected SQLite failure during authorization propagates rather than granting scope."""
    factory, repo = _setup_db(tmp_path)
    ws = "ws_auth_err_01"
    _seed_workspace(factory, ws)
    _seed_doc_and_chunk(factory, repo, ws, "doc_auth")

    mgr = WorkspaceIndexManager(factory, repo, backend_factory=_FakeBackend())
    mgr.rebuild_workspace(ws)

    def _boom(*args, **kwargs):
        raise RuntimeError("sqlite read failure")

    monkeypatch.setattr(mgr, "_load_ready_doc_versions", _boom)
    with pytest.raises(RuntimeError, match="sqlite read failure"):
        mgr.build_authorization_scope(ws)
