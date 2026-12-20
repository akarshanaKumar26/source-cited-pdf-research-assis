"""Cryptographically random local session token store and verification.

Token lifecycle:
- Tokens are 256-bit random URL-safe strings generated via `secrets.token_urlsafe(32)`.
- Only SHA-256 digests of tokens are stored in memory; plaintext tokens are never
  stored server-side, logged, or placed in URLs.
- Sessions expire after `local_session_ttl_seconds` (default 3600s) and can be
  renewed via `POST /api/v1/auth/local-session/renew` while valid.
"""

import hashlib
import secrets
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from backend.app.core.errors import PlatformError


@dataclass(frozen=True, slots=True)
class LocalSession:
    """Metadata for an active local session (never stores plaintext token)."""

    token_hash: str
    issued_at: datetime
    expires_at: datetime


class LocalSessionStore:
    """Thread-safe in-memory store for local companion session tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, LocalSession] = {}

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def issue_session(self, ttl_seconds: int = 3600) -> tuple[str, LocalSession]:
        """Issue a new cryptographically random local session token."""
        token = secrets.token_urlsafe(32)
        token_hash = self._hash_token(token)
        now = datetime.now(UTC)
        session = LocalSession(
            token_hash=token_hash,
            issued_at=now,
            expires_at=now + timedelta(seconds=ttl_seconds),
        )
        with self._lock:
            self._sessions[token_hash] = session
        return token, session

    def verify_token(self, token: str) -> LocalSession:
        """Verify a bearer token and reject missing, invalid, or expired sessions."""
        if not token or len(token) < 16:
            raise PlatformError(
                error_code="INVALID_SESSION_TOKEN",
                message="Invalid local session token.",
                status_code=401,
            )
        token_hash = self._hash_token(token)
        with self._lock:
            session = self._sessions.get(token_hash)
            if session is None:
                raise PlatformError(
                    error_code="INVALID_SESSION_TOKEN",
                    message="Invalid local session token.",
                    status_code=401,
                )
            if datetime.now(UTC) >= session.expires_at:
                del self._sessions[token_hash]
                raise PlatformError(
                    error_code="EXPIRED_SESSION_TOKEN",
                    message="Local session token has expired.",
                    status_code=401,
                )
            return session

    def renew_session(self, token: str, ttl_seconds: int = 3600) -> tuple[str, LocalSession]:
        """Atomically verify, invalidate, and rotate a valid session token."""
        if not token or len(token) < 16:
            raise PlatformError(
                error_code="INVALID_SESSION_TOKEN",
                message="Invalid local session token.",
                status_code=401,
            )
        old_hash = self._hash_token(token)
        now = datetime.now(UTC)
        new_token = secrets.token_urlsafe(32)
        new_hash = self._hash_token(new_token)
        new_session = LocalSession(
            token_hash=new_hash,
            issued_at=now,
            expires_at=now + timedelta(seconds=ttl_seconds),
        )
        with self._lock:
            existing = self._sessions.get(old_hash)
            if existing is None:
                raise PlatformError(
                    error_code="INVALID_SESSION_TOKEN",
                    message="Invalid local session token.",
                    status_code=401,
                )
            if now >= existing.expires_at:
                del self._sessions[old_hash]
                raise PlatformError(
                    error_code="EXPIRED_SESSION_TOKEN",
                    message="Local session token has expired.",
                    status_code=401,
                )
            del self._sessions[old_hash]
            self._sessions[new_hash] = new_session
        return new_token, new_session

    def clear(self) -> None:
        """Clear all active sessions (used during shutdown or tests)."""
        with self._lock:
            self._sessions.clear()


_DEFAULT_SESSION_STORE = LocalSessionStore()


def get_local_session_store() -> LocalSessionStore:
    """Return the process-wide local session store."""
    return _DEFAULT_SESSION_STORE
