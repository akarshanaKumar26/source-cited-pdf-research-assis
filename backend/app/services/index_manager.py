"""Platform-owned in-memory workspace retrieval index lifecycle manager (Stage 2B).

Design constraints:
- SQLite TextChunk records remain authoritative; FAISS/BM25 are derived in-memory structures.
- Zero heavyweight ML/vector imports at module import time (no torch, faiss, sentence_transformers,
  or rank_bm25).
- Replacement snapshots are built privately in local variables and published atomically.
- Deleted documents and superseded versions are immediately excluded from authorized retrieval.
- Persisted 'ready' status alone does not establish retrieval readiness after restart.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.errors import (
    ConflictPlatformError,
    NotFoundPlatformError,
    PlatformError,
    PrivacyBoundaryError,
    ProviderUnavailableError,
    ValidationPlatformError,
)
from backend.app.database.session import validate_workspace_id
from backend.app.models.document import DocumentRecord
from backend.app.models.workspace import WorkspaceRecord
from backend.app.repositories.extraction_repository import SQLiteExtractionRepository
from backend.app.schemas.extraction import PersistedTextChunk


@dataclass(frozen=True, slots=True)
class WorkspaceIndexSnapshot:
    """Immutable published retrieval index snapshot for a single local_private workspace."""

    workspace_id: str
    generation: int
    built_at: datetime
    document_versions: Mapping[str, int]
    chunk_count: int
    faiss_store: Any
    bm25_store: Any


@dataclass(frozen=True, slots=True)
class AuthorizedRetrievalScope:
    """Platform-resolved retrieval eligibility scope.

    Field-compatible with ``intelligence.retrieval.dense.RetrievalAuthorizationScope`` on the
    reviewed intelligence release candidate (workspace_id, authorized_document_ids,
    expected_document_versions).
    """

    workspace_id: str
    authorized_document_ids: frozenset[str]
    expected_document_versions: dict[str, int]


class IndexBackendFactory(Protocol):
    """Injectable seam around intelligence embedding, FAISS, and BM25 implementations."""

    def is_available(self) -> bool:
        """Return True iff embedding and store builders are ready for local execution."""
        ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Compute embedding vectors matching the order of ``texts``."""
        ...

    def build_stores(
        self,
        workspace_id: str,
        chunks: list[PersistedTextChunk],
        vectors: list[list[float]],
    ) -> tuple[Any, Any]:
        """Build fresh (faiss_store, bm25_store) instances from chunks and vectors."""
        ...


class WorkspaceIndexManager:
    """Thread-safe lifecycle manager for derived in-memory workspace retrieval indexes."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        extraction_repo: SQLiteExtractionRepository,
        backend_factory: IndexBackendFactory | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._extraction_repo = extraction_repo
        self._backend_factory = backend_factory
        self._meta_lock = threading.Lock()
        self._workspace_locks: dict[str, threading.Lock] = {}
        self._snapshots: dict[str, WorkspaceIndexSnapshot] = {}
        self._generations: dict[str, int] = {}
        self._invalidated_docs: dict[str, set[str]] = {}

    def _get_workspace_lock(self, workspace_id: str) -> threading.Lock:
        with self._meta_lock:
            lock = self._workspace_locks.get(workspace_id)
            if lock is None:
                lock = threading.Lock()
                self._workspace_locks[workspace_id] = lock
            return lock

    def _require_local_workspace(self, session: Session, workspace_id: str) -> WorkspaceRecord:
        safe_ws_id = validate_workspace_id(workspace_id)
        ws = session.get(WorkspaceRecord, safe_ws_id)
        if ws is None:
            raise NotFoundPlatformError(
                "Workspace not found.",
                error_code="WORKSPACE_NOT_FOUND",
            )
        if ws.privacy_mode != "local_private":
            raise PrivacyBoundaryError(
                "Only local_private workspaces are enabled.",
                error_code="CLOUD_SYNC_NOT_ENABLED",
            )
        return ws

    def _load_ready_doc_versions(
        self,
        workspace_id: str,
        *,
        include_document: tuple[str, int] | None = None,
    ) -> dict[str, int]:
        with self._session_factory() as session:
            ws = self._require_local_workspace(session, workspace_id)
            rows = session.execute(
                select(DocumentRecord.document_id, DocumentRecord.document_version).where(
                    DocumentRecord.workspace_id == ws.workspace_id,
                    DocumentRecord.processing_state == "ready",
                )
            ).all()
            versions = {doc_id: doc_ver for doc_id, doc_ver in rows}
            if include_document is not None:
                inc_doc_id, inc_doc_ver = include_document
                inc_doc = session.get(DocumentRecord, inc_doc_id)
                if inc_doc is None or inc_doc.workspace_id != ws.workspace_id:
                    raise NotFoundPlatformError(
                        "Document not found in workspace.",
                        error_code="DOCUMENT_NOT_FOUND",
                    )
                if inc_doc.document_version != inc_doc_ver:
                    raise ConflictPlatformError(
                        "Document version changed during index build.",
                        error_code="DOCUMENT_VERSION_MISMATCH",
                    )
                versions[inc_doc.document_id] = inc_doc.document_version
            return versions

    def is_available(self) -> bool:
        """Return True iff an injectable backend factory is configured and reports available."""
        return self._backend_factory is not None and bool(self._backend_factory.is_available())

    def has_ready_documents(self, workspace_id: str) -> bool:
        """Return True iff SQLite holds at least one ready document in this local_private ws."""
        safe_ws_id = validate_workspace_id(workspace_id)
        return bool(self._load_ready_doc_versions(safe_ws_id))

    def get_snapshot(self, workspace_id: str) -> WorkspaceIndexSnapshot | None:
        """Return the currently published snapshot for ``workspace_id``, or None."""
        safe_ws_id = validate_workspace_id(workspace_id)
        with self._meta_lock:
            return self._snapshots.get(safe_ws_id)

    def is_document_indexed(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> bool:
        """Return True iff the exact document version is published and not invalidated."""
        safe_ws_id = validate_workspace_id(workspace_id)
        with self._meta_lock:
            snap = self._snapshots.get(safe_ws_id)
            if snap is None:
                return False
            if document_id in self._invalidated_docs.get(safe_ws_id, ()):
                return False
            return snap.document_versions.get(document_id) == document_version

    @contextmanager
    def hold_document_validity(
        self,
        workspace_id: str,
        document_id: str,
        document_version: int,
    ) -> Iterator[bool]:
        """Hold ``_meta_lock`` across caller's final readiness commit if doc/version is valid.

        Lock ordering contract: callers holding SQLite ``BEGIN IMMEDIATE`` may enter this
        context manager safely because ``_meta_lock`` is never held while acquiring SQLite
        write locks or ``_workspace_locks``.
        """
        safe_ws_id = validate_workspace_id(workspace_id)
        with self._meta_lock:
            snap = self._snapshots.get(safe_ws_id)
            valid = (
                self.is_available()
                and snap is not None
                and document_id not in self._invalidated_docs.get(safe_ws_id, ())
                and snap.document_versions.get(document_id) == document_version
            )
            yield valid

    def build_authorization_scope(
        self,
        workspace_id: str,
        requested_document_ids: list[str] | None = None,
    ) -> AuthorizedRetrievalScope:
        """Compute retrieval eligibility intersecting SQLite state and published snapshot.

        Always consults SQLite so deleted documents, superseded versions, and unindexed
        persisted-ready documents after restart are never treated as retrievable.
        """
        safe_ws_id = validate_workspace_id(workspace_id)
        ready_versions = self._load_ready_doc_versions(safe_ws_id)

        with self._meta_lock:
            snap = self._snapshots.get(safe_ws_id)
            invalidated = set(self._invalidated_docs.get(safe_ws_id, ()))

        if snap is None or not ready_versions:
            return AuthorizedRetrievalScope(
                workspace_id=safe_ws_id,
                authorized_document_ids=frozenset(),
                expected_document_versions={},
            )

        eligible: dict[str, int] = {}
        for doc_id, doc_ver in ready_versions.items():
            if doc_id in invalidated:
                continue
            if snap.document_versions.get(doc_id) == doc_ver:
                eligible[doc_id] = doc_ver

        if requested_document_ids is not None:
            requested = {doc_id for doc_id in requested_document_ids if doc_id}
            allowed_ids = frozenset(eligible).intersection(requested)
        else:
            allowed_ids = frozenset(eligible)

        return AuthorizedRetrievalScope(
            workspace_id=safe_ws_id,
            authorized_document_ids=allowed_ids,
            expected_document_versions={doc_id: eligible[doc_id] for doc_id in allowed_ids},
        )

    def _validate_vectors_and_stores(
        self,
        chunks: list[PersistedTextChunk],
        vectors: list[list[float]],
        faiss_store: Any,
        bm25_store: Any,
    ) -> None:
        if len(vectors) != len(chunks):
            raise ValidationPlatformError(
                "Embedding vector count does not match chunk count.",
                error_code="INDEX_VALIDATION_FAILED",
                status_code=500,
            )
        if vectors:
            expected_dim = len(vectors[0])
            if expected_dim == 0 or any(len(vec) != expected_dim for vec in vectors):
                raise ValidationPlatformError(
                    "Embedding vectors have inconsistent or empty dimensions.",
                    error_code="INDEX_VALIDATION_FAILED",
                    status_code=500,
                )
        for label, store in (("faiss_store", faiss_store), ("bm25_store", bm25_store)):
            if store is None:
                raise ValidationPlatformError(
                    f"Built {label} is unexpectedly missing.",
                    error_code="INDEX_VALIDATION_FAILED",
                    status_code=500,
                )
            store_count = getattr(store, "count", None)
            if isinstance(store_count, int) and store_count != len(chunks):
                raise ValidationPlatformError(
                    f"Built {label} chunk count does not match expected chunk count.",
                    error_code="INDEX_VALIDATION_FAILED",
                    status_code=500,
                )

    def rebuild_workspace(
        self,
        workspace_id: str,
        *,
        include_document: tuple[str, int] | None = None,
    ) -> WorkspaceIndexSnapshot:
        """Build a fresh workspace index snapshot privately and publish it atomically."""
        safe_ws_id = validate_workspace_id(workspace_id)
        if self._backend_factory is None or not self._backend_factory.is_available():
            raise ProviderUnavailableError(
                "Embedding and retrieval indexing backend is not configured.",
                error_code="INDEXING_NOT_CONFIGURED",
                retryable=False,
            )

        ws_lock = self._get_workspace_lock(safe_ws_id)
        with ws_lock:
            # Verify workspace existence & privacy boundary before acquiring build work.
            with self._meta_lock:
                captured_gen = self._generations.get(safe_ws_id, 0)

            try:
                doc_entries = self._extraction_repo.list_workspace_ready_chunks(
                    safe_ws_id,
                    include_document=include_document,
                )
                doc_versions: dict[str, int] = {}
                all_chunks: list[PersistedTextChunk] = []
                for doc_id, doc_ver, chunks in doc_entries:
                    doc_versions[doc_id] = doc_ver
                    all_chunks.extend(chunks)

                vectors: list[list[float]] = (
                    self._backend_factory.embed_texts([c.text for c in all_chunks])
                    if all_chunks
                    else []
                )
                faiss_store, bm25_store = self._backend_factory.build_stores(
                    safe_ws_id,
                    all_chunks,
                    vectors,
                )
                self._validate_vectors_and_stores(all_chunks, vectors, faiss_store, bm25_store)

                # Recheck SQLite eligibility immediately prior to atomic publication.
                current_versions = self._load_ready_doc_versions(
                    safe_ws_id,
                    include_document=include_document,
                )
                if current_versions != doc_versions:
                    raise ConflictPlatformError(
                        "Workspace document eligibility changed during index rebuild.",
                        error_code="INDEX_BUILD_STALE",
                    )

                with self._meta_lock:
                    if self._generations.get(safe_ws_id, 0) != captured_gen:
                        raise ConflictPlatformError(
                            "Workspace index was invalidated during rebuild; stale snapshot discarded.",
                            error_code="INDEX_BUILD_STALE",
                        )
                    next_gen = captured_gen + 1
                    snapshot = WorkspaceIndexSnapshot(
                        workspace_id=safe_ws_id,
                        generation=next_gen,
                        built_at=datetime.now(UTC),
                        document_versions=MappingProxyType(dict(doc_versions)),
                        chunk_count=len(all_chunks),
                        faiss_store=faiss_store,
                        bm25_store=bm25_store,
                    )
                    self._snapshots[safe_ws_id] = snapshot
                    self._generations[safe_ws_id] = next_gen
                    self._invalidated_docs.pop(safe_ws_id, None)
                    return snapshot
            except PlatformError:
                raise
            except Exception as exc:
                raise PlatformError(
                    error_code="INDEX_BUILD_FAILED",
                    message="Failed to build workspace retrieval index.",
                    status_code=500,
                ) from exc

    def invalidate_document(self, workspace_id: str, document_id: str) -> None:
        """Immediately exclude ``document_id`` from authorization without dropping other docs."""
        safe_ws_id = validate_workspace_id(workspace_id)
        with self._meta_lock:
            self._generations[safe_ws_id] = self._generations.get(safe_ws_id, 0) + 1
            self._invalidated_docs.setdefault(safe_ws_id, set()).add(document_id)

    def invalidate_workspace(self, workspace_id: str) -> None:
        """Discard the published snapshot and advance generation for ``workspace_id``."""
        safe_ws_id = validate_workspace_id(workspace_id)
        with self._meta_lock:
            self._generations[safe_ws_id] = self._generations.get(safe_ws_id, 0) + 1
            self._snapshots.pop(safe_ws_id, None)
            self._invalidated_docs.pop(safe_ws_id, None)

    def clear(self) -> None:
        """Clear all in-memory snapshots and invalidation tracking state."""
        with self._meta_lock:
            self._snapshots.clear()
            self._generations.clear()
            self._invalidated_docs.clear()
