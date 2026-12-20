"""Local session bootstrap and renewal endpoints."""

from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel

from backend.app.core.config import Settings
from backend.app.core.dependencies import (
    extract_bearer_token,
    get_app_settings,
    get_session_store,
)
from backend.app.core.session import LocalSessionStore

router = APIRouter(prefix="/auth", tags=["auth"])


class LocalSessionResponse(BaseModel):
    """Issued local session token payload (token must not be logged or placed in URLs)."""

    token: str
    token_type: Literal["Bearer"] = "Bearer"
    expires_at: datetime
    ttl_seconds: int


@router.post(
    "/local-session",
    response_model=LocalSessionResponse,
    summary="Bootstrap a local companion session token",
)
async def bootstrap_local_session(
    settings: Annotated[Settings, Depends(get_app_settings)],
    store: Annotated[LocalSessionStore, Depends(get_session_store)],
) -> LocalSessionResponse:
    """Issue a cryptographically random local session token for permitted local clients."""
    ttl = settings.local_session_ttl_seconds
    token, session = store.issue_session(ttl_seconds=ttl)
    return LocalSessionResponse(
        token=token,
        expires_at=session.expires_at,
        ttl_seconds=ttl,
    )


@router.post(
    "/local-session/renew",
    response_model=LocalSessionResponse,
    summary="Renew an active local companion session token",
)
async def renew_local_session(
    settings: Annotated[Settings, Depends(get_app_settings)],
    store: Annotated[LocalSessionStore, Depends(get_session_store)],
    authorization: Annotated[str | None, Header()] = None,
) -> LocalSessionResponse:
    """Rotate a valid bearer token and extend its expiration."""
    token = extract_bearer_token(authorization)
    ttl = settings.local_session_ttl_seconds
    new_token, session = store.renew_session(token, ttl_seconds=ttl)
    return LocalSessionResponse(
        token=new_token,
        expires_at=session.expires_at,
        ttl_seconds=ttl,
    )
