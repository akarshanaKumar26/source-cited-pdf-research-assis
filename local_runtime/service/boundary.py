"""Local companion endpoint security and loopback boundary checks.

Future Phase 2+/9 hardening notes:
- Enforce per-session localhost bearer token or HMAC header for mutating endpoints.
- Reject non-loopback Host headers and untrusted Origin headers to prevent DNS
  rebinding and cross-site request forgery against 127.0.0.1.
"""

from urllib.parse import urlparse

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_allowed_local_origin(origin: str | None, allowed_origins: list[str]) -> bool:
    """Validate that an incoming browser Origin is explicitly permitted."""
    if not origin:
        return False
    return origin.rstrip("/") in {o.rstrip("/") for o in allowed_origins}


def is_loopback_bind_host(host: str) -> bool:
    """Ensure the local companion binds only to a loopback interface."""
    normalized = host.strip().lower()
    if normalized in LOOPBACK_HOSTS:
        return True
    parsed = urlparse(f"http://{normalized}")
    return (parsed.hostname or "").lower() in LOOPBACK_HOSTS
