"""Privacy and runtime routing boundary enforcement for local_private and cloud_synced modes."""

from dataclasses import dataclass
from urllib.parse import urlparse

from backend.app.core.config import Settings
from backend.app.core.errors import PrivacyBoundaryError
from backend.app.schemas.contracts import WorkspacePrivacyConfig, WorkspacePrivacyMode

LOCALHOST_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """Resolved runtime target for a workspace request."""

    privacy_mode: WorkspacePrivacyMode
    target_base_url: str
    is_local_only: bool


def is_localhost_url(url: str) -> bool:
    """Return True only when the URL targets a loopback host over http(s)."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    return parsed.hostname.lower() in LOCALHOST_HOSTS


def resolve_runtime_target(
    privacy_config: WorkspacePrivacyConfig,
    settings: Settings,
    requested_target_url: str | None = None,
) -> RoutingDecision:
    """Enforce privacy routing rules and prevent accidental hosted routing of local_private."""
    if privacy_config.privacy_mode == "local_private":
        target = requested_target_url or settings.local_runtime_url
        if not is_localhost_url(target):
            raise PrivacyBoundaryError(
                "local_private workspaces must only route to a localhost companion runtime.",
                error_code="LOCAL_PRIVATE_HOSTED_ROUTING_BLOCKED",
            )
        return RoutingDecision(
            privacy_mode="local_private",
            target_base_url=target.rstrip("/"),
            is_local_only=True,
        )

    if not privacy_config.sync_consent_granted or privacy_config.sync_consent_timestamp is None:
        raise PrivacyBoundaryError(
            "cloud_synced workspaces require explicit sync_consent_granted and timestamp.",
            error_code="CLOUD_SYNC_CONSENT_REQUIRED",
        )

    target = requested_target_url or settings.cloud_api_base_url
    if not target:
        raise PrivacyBoundaryError(
            "cloud_synced target URL is not configured in Phase 1.",
            error_code="CLOUD_RUNTIME_UNCONFIGURED",
        )

    return RoutingDecision(
        privacy_mode="cloud_synced",
        target_base_url=target.rstrip("/"),
        is_local_only=False,
    )
