import type { ErrorResponse, WorkspacePrivacyMode } from "@/types/contracts";

export function PrivacyModeBadge({ mode }: { mode: WorkspacePrivacyMode }) {
  const isLocal = mode === "local_private";
  return (
    <span
      className={
        isLocal
          ? "inline-flex items-center rounded-full border border-emerald-300 bg-emerald-50 px-2.5 py-1 text-xs font-medium text-emerald-800"
          : "inline-flex items-center rounded-full border border-sky-300 bg-sky-50 px-2.5 py-1 text-xs font-medium text-sky-800"
      }
    >
      {isLocal ? "Local-Private (On-Device)" : "Cloud-Synced"}
    </span>
  );
}

export function LoadingBanner({ label }: { label: string }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="rounded-md border border-slate-200 bg-slate-50 p-3 text-sm text-slate-600"
    >
      {label}
    </div>
  );
}

export function ErrorBanner({
  title,
  message,
  error,
}: {
  title: string;
  message?: string | null;
  error?: ErrorResponse | null;
}) {
  return (
    <div
      role="alert"
      className="rounded-md border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900"
    >
      <p className="font-medium">{title}</p>
      {error && (
        <p className="mt-1 text-xs font-mono text-amber-800">
          {error.error_code}: {error.message}
        </p>
      )}
      {!error && message && (
        <p className="mt-1 text-xs text-amber-800">{message}</p>
      )}
    </div>
  );
}
