"""SQLite engine, session management, and isolated local workspace directory helpers."""

import re
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.errors import ValidationPlatformError
from backend.app.models.workspace import Base

WORKSPACE_ID_REGEX = re.compile(r"^ws_[a-zA-Z0-9_-]{8,60}$")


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
    base_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir = (base_dir / "workspaces" / safe_id).resolve()
    if not workspace_dir.is_relative_to(base_dir):
        raise ValidationPlatformError(
            "Workspace storage path escapes configured root.",
            error_code="WORKSPACE_PATH_VIOLATION",
            status_code=422,
        )
    workspace_dir.mkdir(parents=True, exist_ok=True)
    return workspace_dir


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
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
