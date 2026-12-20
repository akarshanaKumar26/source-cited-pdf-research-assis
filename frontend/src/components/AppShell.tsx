import type { ReactNode } from "react";

import { PrivacyModeBadge } from "@/components/StatusStates";
import type { WorkspacePrivacyMode } from "@/types/contracts";

interface AppShellProps {
  title: string;
  subtitle?: string;
  privacyMode: WorkspacePrivacyMode;
  isMockAdapter?: boolean;
  children: ReactNode;
}

export function AppShell({
  title,
  subtitle,
  privacyMode,
  isMockAdapter = false,
  children,
}: AppShellProps) {
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-4 px-4 py-5 sm:px-6 lg:px-8">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Platform Foundation
            </p>
            <h1 className="mt-1 text-xl font-bold tracking-tight text-slate-900 sm:text-2xl">
              {title}
            </h1>
            {subtitle && (
              <p className="mt-1 text-sm text-slate-600">{subtitle}</p>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <PrivacyModeBadge mode={privacyMode} />
            {isMockAdapter && (
              <span className="inline-flex items-center rounded-full border border-amber-300 bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-800">
                Dev Test Adapter (Mock)
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-4 py-8 sm:px-6 lg:px-8">
        {children}
      </main>
    </div>
  );
}
