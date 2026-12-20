"use client";

import { useCallback, useEffect, useState } from "react";

import { AppShell } from "@/components/AppShell";
import { ErrorBanner, LoadingBanner } from "@/components/StatusStates";
import { WorkspaceManager } from "@/components/WorkspaceManager";
import {
  ApiClientError,
  createApiClient,
  type HealthPayload,
  type RuntimeBoundaryPayload,
  type StatusPayload,
} from "@/lib/api-client";
import { FRONTEND_CONFIG } from "@/lib/config";
import type { ErrorResponse } from "@/types/contracts";

export default function DevelopmentStatusPage() {
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [statusData, setStatusData] = useState<StatusPayload | null>(null);
  const [boundary, setBoundary] = useState<RuntimeBoundaryPayload | null>(null);
  const [connectionState, setConnectionState] = useState<
    "checking" | "connected" | "unreachable"
  >("checking");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [structuredError, setStructuredError] = useState<ErrorResponse | null>(
    null
  );

  const checkBackend = useCallback(async () => {
    setConnectionState("checking");
    setErrorMessage(null);
    setStructuredError(null);
    try {
      const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
      const [healthJson, statusJson, boundaryJson] = await Promise.all([
        client.getHealth(),
        client.getStatus(),
        client.getRuntimeBoundary(),
      ]);
      setHealth(healthJson);
      setStatusData(statusJson);
      setBoundary(boundaryJson);
      setConnectionState("connected");
    } catch (err) {
      setHealth(null);
      setStatusData(null);
      setBoundary(null);
      setConnectionState("unreachable");
      if (err instanceof ApiClientError) {
        setErrorMessage(err.message);
        setStructuredError(err.errorResponse);
      } else {
        setErrorMessage(
          err instanceof Error ? err.message : "Failed to reach backend service"
        );
      }
    }
  }, []);

  useEffect(() => {
    void checkBackend();
  }, [checkBackend]);

  const activePrivacyMode =
    statusData?.default_privacy_mode ?? FRONTEND_CONFIG.defaultPrivacyMode;

  return (
    <AppShell
      title="Source-Cited PDF Research Assistant"
      subtitle="An Evidence-Verified Retrieval-Augmented Framework for Source-Cited Question Answering over PDF Documents."
      privacyMode={activePrivacyMode}
      isMockAdapter={Boolean(boundary?.intelligence_is_mock)}
    >
      <section className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-xs">
          <h2 className="text-sm font-medium text-slate-500">
            Frontend Foundation
          </h2>
          <p className="mt-2 text-lg font-semibold text-emerald-700">
            Operational
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Next.js App Router + Typed v1.0.0 Contracts
          </p>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-xs">
          <h2 className="text-sm font-medium text-slate-500">
            Development Phase
          </h2>
          <p className="mt-2 text-base font-semibold text-slate-900">
            {statusData?.phase ?? "Phase 1: Product & Platform Foundation"}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Runtime Target:{" "}
            <code className="rounded bg-slate-100 px-1 py-0.5">
              {FRONTEND_CONFIG.localRuntimeUrl}
            </code>
          </p>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-xs">
          <h2 className="text-sm font-medium text-slate-500">
            Intelligence Adapter
          </h2>
          <p className="mt-2 text-base font-semibold text-slate-900">
            {boundary?.intelligence_provider ?? "unconfigured"}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Status: {boundary?.intelligence_status ?? "checking"}
          </p>
        </div>
      </section>

      <section className="mt-6 rounded-lg border border-slate-200 bg-white p-5 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Backend Connection Status
            </h2>
            <p className="text-xs text-slate-500">
              Endpoint:{" "}
              <code className="rounded bg-slate-100 px-1 py-0.5">
                {FRONTEND_CONFIG.localRuntimeUrl}/health
              </code>
            </p>
          </div>
          <button
            type="button"
            onClick={() => void checkBackend()}
            className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            Refresh Check
          </button>
        </div>

        <div className="mt-4">
          {connectionState === "checking" && (
            <LoadingBanner label="Checking backend liveness and runtime boundary..." />
          )}
          {connectionState === "connected" && health && (
            <div className="rounded-md bg-emerald-50 p-3 text-sm text-emerald-900">
              <p className="font-medium">
                Connected — status: <code>{health.status}</code> (v
                {health.version})
              </p>
            </div>
          )}
          {connectionState === "unreachable" && (
            <ErrorBanner
              title="Backend unreachable"
              message={errorMessage}
              error={structuredError}
            />
          )}
        </div>

        {statusData && (
          <div className="mt-5 border-t border-slate-100 pt-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Reported Backend Capabilities
            </h3>
            <ul className="mt-2 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {Object.entries(statusData.capabilities).map(([name, info]) => (
                <li
                  key={name}
                  className="flex items-center justify-between rounded border border-slate-100 bg-slate-50 px-3 py-2 text-xs"
                >
                  <span className="font-medium text-slate-700">{name}</span>
                  <span
                    className={
                      info.implemented
                        ? "font-semibold text-emerald-700"
                        : "text-slate-500"
                    }
                  >
                    {info.status}
                  </span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>

      <WorkspaceManager />
    </AppShell>
  );
}
