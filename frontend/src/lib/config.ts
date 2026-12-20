import type { WorkspacePrivacyMode } from "@/types/contracts";

export interface FrontendConfig {
  localRuntimeUrl: string;
  cloudApiBaseUrl: string | null;
  defaultPrivacyMode: WorkspacePrivacyMode;
}

export const FRONTEND_CONFIG: FrontendConfig = {
  localRuntimeUrl:
    process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000",
  cloudApiBaseUrl: process.env.NEXT_PUBLIC_CLOUD_API_BASE_URL ?? null,
  defaultPrivacyMode:
    process.env.NEXT_PUBLIC_DEFAULT_PRIVACY_MODE === "cloud_synced"
      ? "cloud_synced"
      : "local_private",
};

const LOCALHOST_HOSTNAMES = new Set(["127.0.0.1", "localhost", "::1"]);

export function isLocalhostUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    return (
      (parsed.protocol === "http:" || parsed.protocol === "https:") &&
      LOCALHOST_HOSTNAMES.has(parsed.hostname.toLowerCase())
    );
  } catch {
    return false;
  }
}

/**
 * Resolve the API base URL for a workspace privacy mode.
 * Prevents local_private requests from ever being routed to a hosted URL.
 */
export function resolveApiBaseUrl(privacyMode: WorkspacePrivacyMode): string {
  if (privacyMode === "local_private") {
    if (!isLocalhostUrl(FRONTEND_CONFIG.localRuntimeUrl)) {
      throw new Error(
        "Privacy boundary violation: local_private mode requires a localhost companion URL."
      );
    }
    return FRONTEND_CONFIG.localRuntimeUrl.replace(/\/+$/, "");
  }

  if (!FRONTEND_CONFIG.cloudApiBaseUrl) {
    throw new Error(
      "Cloud API URL is not configured for cloud_synced mode in Phase 1."
    );
  }
  return FRONTEND_CONFIG.cloudApiBaseUrl.replace(/\/+$/, "");
}
