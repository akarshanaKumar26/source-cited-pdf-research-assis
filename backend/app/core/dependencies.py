"""Application dependency injection providers."""

from typing import Annotated

from fastapi import Depends, Header, Request

from backend.app.core.config import Settings, get_settings
from backend.app.core.errors import PlatformError, ProviderUnavailableError
from backend.app.core.session import LocalSession, LocalSessionStore, get_local_session_store
from backend.app.services.authorized_qa_adapter import AuthorizedQAIntelligenceAdapter
from backend.app.services.conversation_service import (
    SQLiteConversationService,
    build_sqlite_conversation_service,
)
from backend.app.services.document_service import (
    SQLiteDocumentService,
    build_sqlite_document_service,
)
from backend.app.services.intelligence_boundary import (
    IntelligenceAdapter,
    UnconfiguredIntelligenceAdapter,
)
from backend.app.services.test_intelligence_adapter import DeterministicTestIntelligenceAdapter
from backend.app.services.workspace_service import (
    WorkspaceService,
    build_sqlite_workspace_service,
)


def get_app_settings() -> Settings:
    """Provide application settings."""
    return get_settings()


def get_session_store() -> LocalSessionStore:
    """Provide the local session store."""
    return get_local_session_store()


def extract_bearer_token(authorization: str | None) -> str:
    """Extract and validate a Bearer token from the Authorization header."""
    if not authorization:
        raise PlatformError(
            error_code="MISSING_SESSION_TOKEN",
            message="Local session authentication is required.",
            status_code=401,
        )
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise PlatformError(
            error_code="INVALID_SESSION_TOKEN",
            message="Authorization header must use Bearer token format.",
            status_code=401,
        )
    return parts[1].strip()


def require_local_session(
    store: Annotated[LocalSessionStore, Depends(get_session_store)],
    authorization: Annotated[str | None, Header()] = None,
) -> LocalSession:
    """Require a valid, non-expired local session token."""
    token = extract_bearer_token(authorization)
    return store.verify_token(token)


def get_intelligence_adapter(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> IntelligenceAdapter:
    """Resolve the active intelligence adapter without silent production mocking."""
    mode = settings.intelligence_provider_mode
    if mode == "deterministic_test":
        if settings.app_env.lower() == "production":
            raise ProviderUnavailableError(
                "Test intelligence adapter is forbidden in production.",
                retryable=False,
            )
        return DeterministicTestIntelligenceAdapter()
    if mode == "intelligence_package":
        index_manager = getattr(request.app.state, "index_manager", None)
        if index_manager is None:
            raise ProviderUnavailableError(
                "Workspace index manager is not initialized.",
                error_code="INDEX_UNAVAILABLE",
                retryable=True,
            )
        qa_runner = getattr(request.app.state, "qa_runner", None)
        return AuthorizedQAIntelligenceAdapter(
            index_manager=index_manager,
            qa_runner=qa_runner,
        )
    return UnconfiguredIntelligenceAdapter()


def get_workspace_service(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> WorkspaceService:
    """Provide the SQLite-backed workspace management service."""
    return build_sqlite_workspace_service(
        sqlite_path=settings.local_sqlite_path,
        storage_root=settings.local_storage_dir,
    )


def get_document_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> SQLiteDocumentService:
    """Provide the SQLite-backed document upload and job lifecycle service."""
    index_manager = getattr(request.app.state, "index_manager", None)
    return build_sqlite_document_service(
        sqlite_path=settings.local_sqlite_path,
        storage_root=settings.local_storage_dir,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        index_manager=index_manager,
    )


def get_conversation_service(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> SQLiteConversationService:
    """Provide the SQLite-backed workspace-scoped conversation service."""
    return build_sqlite_conversation_service(sqlite_path=settings.local_sqlite_path)
