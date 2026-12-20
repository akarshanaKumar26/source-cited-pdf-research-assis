"""Local companion endpoint security and loopback boundary checks.

Host/Origin policy:
- Host header must resolve to a loopback host (127.0.0.1, localhost, ::1) or
  Starlette's synthetic 'testserver' in non-production test environments.
- Browser state-changing requests (POST, PUT, PATCH, DELETE) with an Origin
  header must match the explicit CORS/local origin allowlist.
- Requests without an Origin header are permitted only as non-browser local
  clients (unless Sec-Fetch-Site indicates cross-site) and still require Host
  validation and local session bearer authentication on protected routes.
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


def is_allowed_host_header(
    host_header: str | None,
    *,
    allow_testserver: bool = False,
) -> bool:
    """Validate incoming HTTP Host header against loopback hosts to block DNS rebinding."""
    if not host_header or not host_header.strip():
        return False
    candidate = host_header.strip()
    if "@" in candidate or "/" in candidate or "\\" in candidate:
        return False
    parsed = urlparse(f"http://{candidate}")
    hostname = (parsed.hostname or "").lower()
    if hostname in LOOPBACK_HOSTS:
        return True
    return allow_testserver and hostname == "testserver"
