"use client";

import { useCallback, useEffect, useState } from "react";

interface HealthPayload {
  status: string;
  service: string;
  version: string;
}

interface CapabilityStatus {
  implemented: boolean;
  status: string;
}

interface StatusPayload {
  service: string;
  version: string;
  environment: string;
  phase: string;
  default_privacy_mode: string;
  capabilities: Record<string, CapabilityStatus>;
}

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";

export default function DevelopmentStatusPage() {
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [statusData, setStatusData] = useState<StatusPayload | null>(null);
  const [connectionState, setConnectionState] = useState<
    "checking" | "connected" | "unreachable"
  >("checking");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const checkBackend = useCallback(async () => {
    setConnectionState("checking");
    setErrorMessage(null);
    try {
      const [healthRes, statusRes] = await Promise.all([
        fetch(`${API_BASE_URL}/health`, { cache: "no-store" }),
        fetch(`${API_BASE_URL}/api/v1/status`, { cache: "no-store" }),
      ]);

      if (!healthRes.ok) {
        throw new Error(`Health endpoint returned HTTP ${healthRes.status}`);
      }
      const healthJson: HealthPayload = await healthRes.json();
      setHealth(healthJson);

      if (statusRes.ok) {
        const statusJson: StatusPayload = await statusRes.json();
        setStatusData(statusJson);
      }
      setConnectionState("connected");
    } catch (err) {
      setHealth(null);
      setStatusData(null);
      setConnectionState("unreachable");
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to reach backend service"
      );
    }
  }, []);

  useEffect(() => {
    void checkBackend();
  }, [checkBackend]);

  return (
    <main className="mx-auto max-w-3xl px-4 py-12 sm:px-6 lg:px-8">
      <header className="mb-8 border-b border-slate-200 pb-6">
        <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          Development Foundation Status
        </p>
        <h1 className="mt-2 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
          Source-Cited PDF Research Assistant
        </h1>
        <p className="mt-2 text-sm text-slate-600">
          An Evidence-Verified Retrieval-Augmented Framework for Source-Cited
          Question Answering over PDF Documents.
        </p>
      </header>

      <section className="grid gap-4 sm:grid-cols-2">
        <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-xs">
          <h2 className="text-sm font-medium text-slate-500">
            Frontend Initialization
          </h2>
          <p className="mt-2 text-lg font-semibold text-emerald-700">
            Initialized (Next.js App Router)
          </p>
          <p className="mt-1 text-xs text-slate-500">
            TypeScript + Tailwind CSS active
          </p>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-xs">
          <h2 className="text-sm font-medium text-slate-500">
            Current Development Phase
          </h2>
          <p className="mt-2 text-lg font-semibold text-slate-900">
            {statusData?.phase ?? "Phase 0: Shared Repository Foundation"}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Default Privacy Mode:{" "}
            <code className="rounded bg-slate-100 px-1 py-0.5">
              {statusData?.default_privacy_mode ?? "local_private"}
            </code>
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
                {API_BASE_URL}/health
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
            <p className="text-sm text-slate-600">
              Checking backend liveness...
            </p>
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
            <div className="rounded-md bg-amber-50 p-3 text-sm text-amber-900">
              <p className="font-medium">Backend unreachable</p>
              {errorMessage && (
                <p className="mt-1 text-xs text-amber-800">{errorMessage}</p>
              )}
            </div>
          )}
        </div>

        {statusData && (
          <div className="mt-5 border-t border-slate-100 pt-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Reported Backend Capabilities
            </h3>
            <ul className="mt-2 grid gap-2 sm:grid-cols-2">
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
    </main>
  );
}
