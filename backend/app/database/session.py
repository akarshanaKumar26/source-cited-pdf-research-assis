"""SQLite engine, session management, and isolated local workspace directory helpers."""

import re
import shutil
import threading
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.errors import ValidationPlatformError
from backend.app.models import conversation as _conversation_models  # noqa: F401
from backend.app.models import document as _document_models  # noqa: F401
from backend.app.models import extraction as _extraction_models  # noqa: F401
from backend.app.models.workspace import Base

WORKSPACE_ID_REGEX = re.compile(r"^ws_[a-zA-Z0-9_-]{8,60}$")

_ENGINE_LOCK = threading.Lock()
_ACTIVE_ENGINES: dict[str, Engine] = {}


def validate_workspace_id(workspace_id: str) -> str:
    """Validate an opaque workspace identifier and reject path-like values."""
    if (
        not workspace_id
        or "/" in workspace_id
        or "\\" in workspace_id
        or ".." in workspace_id
        or not WORKSPACE_ID_REGEX.fullmatch(workspace_id)
    ):
        raise ValidationPlatformError(
            "Invalid workspace identifier format.",
            error_code="INVALID_WORKSPACE_ID",
            status_code=422,
        )
    return workspace_id


def resolve_workspace_storage_root(storage_root: str | Path, workspace_id: str) -> Path:
    """Resolve an isolated directory for a workspace inside the configured storage root."""
    safe_id = validate_workspace_id(workspace_id)
    base_dir = Path(storage_root).resolve()
    workspaces_parent = (base_dir / "workspaces").resolve()
    workspaces_parent.mkdir(parents=True, exist_ok=True)
    raw_workspace_dir = workspaces_parent / safe_id
    if raw_workspace_dir.is_symlink():
        raise ValidationPlatformError(
            "Symlinks are not permitted in workspace storage paths.",
            error_code="SYMLINK_ESCAPE_DETECTED",
            status_code=422,
        )
    workspace_dir = raw_workspace_dir.resolve()
    if not workspace_dir.is_relative_to(workspaces_parent) or workspace_dir == workspaces_parent:
        raise ValidationPlatformError(
            "Workspace storage path escapes configured root.",
            error_code="WORKSPACE_PATH_VIOLATION",
            status_code=422,
        )
    workspace_dir.mkdir(parents=True, exist_ok=True)
    return workspace_dir


def cleanup_workspace_storage_root(storage_root: str | Path, workspace_id: str) -> None:
    """Safely remove an isolated workspace directory inside the approved storage root."""
    safe_id = validate_workspace_id(workspace_id)
    base_dir = Path(storage_root).resolve()
    workspaces_parent = (base_dir / "workspaces").resolve()
    workspace_dir = (workspaces_parent / safe_id).resolve()
    if not workspace_dir.is_relative_to(workspaces_parent) or workspace_dir == workspaces_parent:
        raise ValidationPlatformError(
            "Cleanup target escapes configured workspace storage root.",
            error_code="WORKSPACE_PATH_VIOLATION",
            status_code=422,
        )
    if workspace_dir.exists() and workspace_dir.is_dir():
        shutil.rmtree(workspace_dir, ignore_errors=True)


@lru_cache(maxsize=8)
def get_sqlite_session_factory(sqlite_path: str) -> sessionmaker[Session]:
    """Create (and cache) a SQLite engine and initialized sessionmaker."""
    db_path = Path(sqlite_path).resolve()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine: Engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    with _ENGINE_LOCK:
        _ACTIVE_ENGINES[db_path.as_posix()] = engine
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def dispose_sqlite_engine(sqlite_path: str) -> None:
    """Dispose a specific SQLite engine by path without affecting unrelated instances."""
    key = Path(sqlite_path).resolve().as_posix()
    with _ENGINE_LOCK:
        engine = _ACTIVE_ENGINES.pop(key, None)
    if engine is not None:
        engine.dispose()


def dispose_all_sqlite_engines() -> None:
    """Dispose all cached SQLite engines on application shutdown and clear factory cache."""
    with _ENGINE_LOCK:
        engines = list(_ACTIVE_ENGINES.values())
        _ACTIVE_ENGINES.clear()
    for engine in engines:
        engine.dispose()
    get_sqlite_session_factory.cache_clear()
