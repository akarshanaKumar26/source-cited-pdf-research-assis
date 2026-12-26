"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { ConversationPanel } from "@/components/ConversationPanel";
import { PdfViewer, type PdfPageJumpRequest } from "@/components/PdfViewer";
import {
  ErrorBanner,
  LoadingBanner,
  PrivacyModeBadge,
} from "@/components/StatusStates";
import { ApiClientError, createApiClient } from "@/lib/api-client";
import { FRONTEND_CONFIG } from "@/lib/config";
import type {
  DocumentMetadata,
  DocumentProcessingState,
  ErrorResponse,
  EvidenceReference,
  WorkspaceResponse,
} from "@/types/contracts";

const POLL_INTERVAL_MS = 3000;
const MAX_POLL_ATTEMPTS = 40;

function statusBadgeClass(state: DocumentProcessingState): string {
  if (state === "ready") {
    return "border-emerald-300 bg-emerald-50 text-emerald-800";
  }
  if (state === "processing") {
    return "border-sky-300 bg-sky-50 text-sky-800";
  }
  if (state === "failed") {
    return "border-amber-300 bg-amber-50 text-amber-900";
  }
  return "border-slate-300 bg-white text-slate-700";
}

function statusBadgeLabel(state: DocumentProcessingState): string {
  if (state === "ready") return "Ready";
  if (state === "processing") return "Processing";
  if (state === "failed") return "Failed";
  return "Pending";
}

function isIndexingNotConfiguredMessage(message: string | null | undefined): boolean {
  if (!message) return false;
  const lower = message.toLowerCase();
  return lower.includes("indexing") && lower.includes("not configured");
}

export function WorkspaceManager() {
  const [workspaces, setWorkspaces] = useState<WorkspaceResponse[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentMetadata[]>([]);
  const [viewingDoc, setViewingDoc] = useState<DocumentMetadata | null>(null);
  const [pageJumpRequest, setPageJumpRequest] =
    useState<PdfPageJumpRequest | null>(null);
  const [citationError, setCitationError] = useState<string | null>(null);
  const [docsLoading, setDocsLoading] = useState(false);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [pollLimitReached, setPollLimitReached] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [deletingDocId, setDeletingDocId] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [deleteStructuredError, setDeleteStructuredError] =
    useState<ErrorResponse | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [nameInput, setNameInput] = useState("");
  const [descriptionInput, setDescriptionInput] = useState("");
  const [renameInput, setRenameInput] = useState("");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [structuredError, setStructuredError] = useState<ErrorResponse | null>(
    null
  );

  const docsRequestSeqRef = useRef(0);
  const jumpRequestSeqRef = useRef(0);
  const pollAttemptsRef = useRef(0);
  const pollInFlightRef = useRef(false);
  const selectedIdRef = useRef<string | null>(selectedId);
  const mountedRef = useRef(true);

  useEffect(() => {
    selectedIdRef.current = selectedId;
  }, [selectedId]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      docsRequestSeqRef.current += 1;
    };
  }, []);

  const loadWorkspaces = useCallback(async () => {
    setLoading(true);
    setErrorMessage(null);
    setStructuredError(null);
    try {
      const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
      const data = await client.listWorkspaces();
      setWorkspaces(data.workspaces);
      setSelectedId((prev) => {
        if (prev && data.workspaces.some((w) => w.workspace_id === prev)) {
          return prev;
        }
        return data.workspaces[0]?.workspace_id ?? null;
      });
    } catch (err) {
      if (err instanceof ApiClientError) {
        setErrorMessage(err.message);
        setStructuredError(err.errorResponse);
      } else {
        setErrorMessage(
          err instanceof Error ? err.message : "Failed to load workspaces"
        );
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadWorkspaces();
  }, [loadWorkspaces]);

  const loadDocuments = useCallback(
    async (workspaceId: string, options?: { silent?: boolean }) => {
      const silent = options?.silent ?? false;
      if (silent && pollInFlightRef.current) {
        return;
      }
      if (silent) {
        pollInFlightRef.current = true;
      } else {
        pollAttemptsRef.current = 0;
        setPollLimitReached(false);
        setDocsLoading(true);
      }
      const requestId = ++docsRequestSeqRef.current;
      setDocsError(null);
      try {
        const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
        const res = await client.listDocuments(workspaceId);
        if (
          !mountedRef.current ||
          requestId !== docsRequestSeqRef.current ||
          selectedIdRef.current !== workspaceId
        ) {
          return;
        }
        setDocuments(res.documents);
      } catch (err) {
        if (
          !mountedRef.current ||
          requestId !== docsRequestSeqRef.current ||
          selectedIdRef.current !== workspaceId
        ) {
          return;
        }
        if (silent) {
          // Stop automatic polling after a network/auth error to avoid infinite retry loops.
          setPollLimitReached(true);
        }
        if (err instanceof ApiClientError) {
          setDocsError(err.message);
          setStructuredError(err.errorResponse);
        } else {
          setDocsError(
            err instanceof Error ? err.message : "Failed to load documents"
          );
        }
      } finally {
        if (silent) {
          pollInFlightRef.current = false;
        }
        if (
          mountedRef.current &&
          requestId === docsRequestSeqRef.current &&
          selectedIdRef.current === workspaceId &&
          !silent
        ) {
          setDocsLoading(false);
        }
      }
    },
    []
  );

  useEffect(() => {
    docsRequestSeqRef.current += 1;
    pollAttemptsRef.current = 0;
    pollInFlightRef.current = false;
    setPollLimitReached(false);
    setViewingDoc(null);
    setPageJumpRequest(null);
    setCitationError(null);
    setDeleteError(null);
    setDeleteStructuredError(null);
    setDeletingDocId(null);
    setDocsError(null);
    if (selectedId) {
      void loadDocuments(selectedId);
    } else {
      setDocuments([]);
      setDocsLoading(false);
    }
  }, [selectedId, loadDocuments]);

  const hasActiveDocuments = documents.some(
    (doc) =>
      doc.processing_state === "pending" ||
      doc.processing_state === "processing"
  );

  useEffect(() => {
    if (!selectedId || !hasActiveDocuments || pollLimitReached) {
      return;
    }
    const intervalId = window.setInterval(() => {
      if (!mountedRef.current || selectedIdRef.current !== selectedId) {
        return;
      }
      if (pollInFlightRef.current) {
        return;
      }
      if (pollAttemptsRef.current >= MAX_POLL_ATTEMPTS) {
        window.clearInterval(intervalId);
        setPollLimitReached(true);
        return;
      }
      pollAttemptsRef.current += 1;
      void loadDocuments(selectedId, { silent: true });
    }, POLL_INTERVAL_MS);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [selectedId, hasActiveDocuments, pollLimitReached, loadDocuments]);

  const handleOpenCitation = useCallback(
    (evidence: EvidenceReference) => {
      const targetDoc = documents.find(
        (d) => d.document_id === evidence.document_id
      );
      if (!targetDoc) {
        setCitationError(
          `Cited document "${evidence.document_id}" is not available in the selected workspace.`
        );
        return;
      }
      if (targetDoc.document_version !== evidence.document_version) {
        setCitationError(
          `Version mismatch for "${targetDoc.filename}": citation references v${evidence.document_version}, but the workspace holds v${targetDoc.document_version}.`
        );
        return;
      }
      if (!Number.isInteger(evidence.page_number) || evidence.page_number < 1) {
        setCitationError(
          `Invalid citation page number (${String(evidence.page_number)}) for "${targetDoc.filename}".`
        );
        return;
      }
      setCitationError(null);
      setViewingDoc(targetDoc);
      setPageJumpRequest({
        documentId: targetDoc.document_id,
        documentVersion: targetDoc.document_version,
        page: evidence.page_number,
        requestId: ++jumpRequestSeqRef.current,
      });
    },
    [documents]
  );

  const handleDeleteDocument = async (doc: DocumentMetadata) => {
    if (!selectedId) return;
    if (
      doc.processing_state === "pending" ||
      doc.processing_state === "processing"
    ) {
      setDeleteError(
        `"${doc.filename}" cannot be deleted while processing is pending or active.`
      );
      setDeleteStructuredError(null);
      return;
    }
    const confirmed = window.confirm(
      `Permanently delete "${doc.filename}" and its extracted data? This cannot be undone.`
    );
    if (!confirmed) return;

    const targetWorkspaceId = selectedId;
    setDeletingDocId(doc.document_id);
    setDeleteError(null);
    setDeleteStructuredError(null);
    try {
      const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
      await client.deleteDocument(targetWorkspaceId, doc.document_id);
      if (!mountedRef.current || selectedIdRef.current !== targetWorkspaceId) {
        return;
      }
      setDocuments((prev) =>
        prev.filter((item) => item.document_id !== doc.document_id)
      );
      setViewingDoc((curr) =>
        curr?.document_id === doc.document_id ? null : curr
      );
      setPageJumpRequest((curr) =>
        curr?.documentId === doc.document_id ? null : curr
      );
      setCitationError((curr) => {
        if (curr === null) {
          return null;
        }
        if (curr.includes(doc.document_id) || curr.includes(doc.filename)) {
          return null;
        }
        return curr;
      });
    } catch (err) {
      if (!mountedRef.current || selectedIdRef.current !== targetWorkspaceId) {
        return;
      }
      if (err instanceof ApiClientError) {
        setDeleteError(err.message);
        setDeleteStructuredError(err.errorResponse);
      } else {
        setDeleteError(
          err instanceof Error ? err.message : "Failed to delete document."
        );
      }
    } finally {
      if (mountedRef.current && selectedIdRef.current === targetWorkspaceId) {
        setDeletingDocId((curr) => (curr === doc.document_id ? null : curr));
      }
    }
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedId || !selectedFile) return;
    setUploading(true);
    setErrorMessage(null);
    setStructuredError(null);
    try {
      const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
      const res = await client.uploadDocument(selectedId, selectedFile);
      pollAttemptsRef.current = 0;
      setPollLimitReached(false);
      setDocuments((prev) => [res.document, ...prev]);
      setSelectedFile(null);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setErrorMessage(err.message);
        setStructuredError(err.errorResponse);
      } else {
        setErrorMessage(
          err instanceof Error ? err.message : "Failed to upload PDF"
        );
      }
    } finally {
      setUploading(false);
    }
  };

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!nameInput.trim()) return;
    setSubmitting(true);
    setErrorMessage(null);
    setStructuredError(null);
    try {
      const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
      const created = await client.createWorkspace({
        name: nameInput.trim(),
        description: descriptionInput.trim() || null,
        privacy_mode: FRONTEND_CONFIG.defaultPrivacyMode,
      });
      setNameInput("");
      setDescriptionInput("");
      setWorkspaces((prev) => [created, ...prev]);
      setSelectedId(created.workspace_id);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setErrorMessage(err.message);
        setStructuredError(err.errorResponse);
      } else {
        setErrorMessage(
          err instanceof Error ? err.message : "Failed to create workspace"
        );
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleRename = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedId || !renameInput.trim()) return;
    setSubmitting(true);
    setErrorMessage(null);
    setStructuredError(null);
    try {
      const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
      const updated = await client.updateWorkspace(selectedId, {
        name: renameInput.trim(),
      });
      setRenameInput("");
      setWorkspaces((prev) =>
        prev.map((w) => (w.workspace_id === updated.workspace_id ? updated : w))
      );
    } catch (err) {
      if (err instanceof ApiClientError) {
        setErrorMessage(err.message);
        setStructuredError(err.errorResponse);
      } else {
        setErrorMessage(
          err instanceof Error ? err.message : "Failed to rename workspace"
        );
      }
    } finally {
      setSubmitting(false);
    }
  };

  const selectedWorkspace =
    workspaces.find((w) => w.workspace_id === selectedId) ?? null;

  return (
    <section className="mt-6 rounded-lg border border-slate-200 bg-white p-5 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Local-Private Workspaces
          </h2>
          <p className="text-xs text-slate-500">
            Select or create an isolated workspace stored on this device.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadWorkspaces()}
          className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          Reload Workspaces
        </button>
      </div>

      {errorMessage && (
        <div className="mt-4">
          <ErrorBanner
            title="Workspace operation failed"
            message={errorMessage}
            error={structuredError}
          />
        </div>
      )}

      <form onSubmit={(e) => void handleCreate(e)} className="mt-4 grid gap-3 sm:grid-cols-3">
        <input
          type="text"
          value={nameInput}
          onChange={(e) => setNameInput(e.target.value)}
          placeholder="New workspace name"
          aria-label="New workspace name"
          required
          maxLength={120}
          className="rounded-md border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-slate-500 focus:outline-none"
        />
        <input
          type="text"
          value={descriptionInput}
          onChange={(e) => setDescriptionInput(e.target.value)}
          placeholder="Optional description"
          aria-label="Optional description"
          maxLength={500}
          className="rounded-md border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-slate-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={submitting || !nameInput.trim()}
          className="rounded-md bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
        >
          {submitting ? "Saving..." : "Create Workspace"}
        </button>
      </form>

      <div className="mt-5">
        {loading ? (
          <LoadingBanner label="Loading local-private workspaces..." />
        ) : workspaces.length === 0 ? (
          <p className="rounded-md border border-dashed border-slate-200 p-4 text-sm text-slate-500">
            No workspaces created yet. Create your first local-private workspace above.
          </p>
        ) : (
          <ul className="grid gap-2 sm:grid-cols-2">
            {workspaces.map((ws) => {
              const isSelected = ws.workspace_id === selectedId;
              return (
                <li key={ws.workspace_id}>
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedId(ws.workspace_id);
                      setRenameInput("");
                    }}
                    className={`w-full rounded-md border p-3 text-left transition ${
                      isSelected
                        ? "border-slate-900 bg-slate-50"
                        : "border-slate-200 bg-white hover:border-slate-300"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-slate-900">{ws.name}</span>
                      <PrivacyModeBadge mode={ws.privacy_mode} />
                    </div>
                    {ws.description && (
                      <p className="mt-1 text-xs text-slate-600">{ws.description}</p>
                    )}
                    <p className="mt-1 font-mono text-[11px] text-slate-400">
                      {ws.workspace_id}
                    </p>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      {selectedWorkspace && (
        <>
          <form
            onSubmit={(e) => void handleRename(e)}
            className="mt-5 flex flex-wrap items-center gap-3 border-t border-slate-100 pt-4"
          >
            <span className="text-xs font-medium text-slate-600">
              Selected:{" "}
              <strong className="text-slate-900">
                {selectedWorkspace.name}
              </strong>
            </span>
            <input
              type="text"
              value={renameInput}
              onChange={(e) => setRenameInput(e.target.value)}
              placeholder="Rename selected workspace"
              aria-label="Rename selected workspace"
              maxLength={120}
              className="min-w-48 flex-1 rounded-md border border-slate-300 px-3 py-1.5 text-sm text-slate-900 focus:border-slate-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={submitting || !renameInput.trim()}
              className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              Rename
            </button>
          </form>

          <div className="mt-5 border-t border-slate-100 pt-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-900">
                Workspace Documents
              </h3>
              <button
                type="button"
                onClick={() => void loadDocuments(selectedWorkspace.workspace_id)}
                className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Refresh Documents
              </button>
            </div>

            <form
              onSubmit={(e) => void handleUpload(e)}
              className="mt-3 flex flex-wrap items-center gap-3"
            >
              <input
                type="file"
                accept=".pdf,application/pdf"
                aria-label="Select PDF file to upload"
                onChange={(e) =>
                  setSelectedFile(e.target.files?.[0] ?? null)
                }
                className="text-xs text-slate-600 file:mr-3 file:rounded-md file:border file:border-slate-300 file:bg-white file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-slate-700 hover:file:bg-slate-50"
              />
              <button
                type="submit"
                disabled={uploading || !selectedFile}
                className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
              >
                {uploading ? "Uploading..." : "Upload PDF"}
              </button>
            </form>

            <div className="mt-3">
              {docsError && (
                <div className="mb-3 space-y-2">
                  <ErrorBanner
                    title="Failed to load documents"
                    message={docsError}
                    error={structuredError}
                  />
                  <button
                    type="button"
                    onClick={() =>
                      void loadDocuments(selectedWorkspace.workspace_id)
                    }
                    className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
                  >
                    Retry
                  </button>
                </div>
              )}
              {deleteError && (
                <div className="mb-3">
                  <ErrorBanner
                    title="Unable to delete document"
                    message={deleteError}
                    error={deleteStructuredError}
                  />
                </div>
              )}
              {hasActiveDocuments && pollLimitReached && (
                <p
                  role="status"
                  aria-live="polite"
                  className="mb-3 rounded-md border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-700"
                >
                  Automatic status refresh paused after {MAX_POLL_ATTEMPTS}{" "}
                  checks. Use Refresh Documents to check processing status.
                </p>
              )}
              {docsLoading ? (
                <LoadingBanner label="Loading workspace documents..." />
              ) : documents.length === 0 ? (
                <p className="rounded-md border border-dashed border-slate-200 p-3 text-xs text-slate-500">
                  No PDFs uploaded to this workspace yet.
                </p>
              ) : (
                <ul className="space-y-2">
                  {documents.map((doc) => {
                    const isViewing =
                      viewingDoc?.document_id === doc.document_id;
                    const indexingUnavailable =
                      doc.processing_state === "failed" &&
                      isIndexingNotConfiguredMessage(doc.error_message);
                    return (
                      <li
                        key={doc.document_id}
                        className={`rounded-md border px-3 py-2 text-xs ${
                          isViewing
                            ? "border-slate-900 bg-slate-100"
                            : "border-slate-200 bg-slate-50"
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="min-w-0">
                            <p className="truncate font-medium text-slate-900">
                              {doc.filename}
                            </p>
                            <p className="font-mono text-[11px] text-slate-500">
                              {doc.document_id}
                              {` • v${doc.document_version}`}
                              {doc.page_count > 0
                                ? ` • ${doc.page_count} ${doc.page_count === 1 ? "page" : "pages"}`
                                : ""}
                              {doc.file_size_bytes != null
                                ? ` • ${Math.max(1, Math.round(doc.file_size_bytes / 1024))} KB`
                                : ""}
                              {` • ${new Date(doc.created_at).toLocaleString()}`}
                            </p>
                          </div>
                          <div className="flex items-center gap-2">
                            <span
                              className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${statusBadgeClass(doc.processing_state)}`}
                            >
                              {statusBadgeLabel(doc.processing_state)}
                            </span>
                            <button
                              type="button"
                              onClick={() => {
                                setPageJumpRequest(null);
                                setCitationError(null);
                                setViewingDoc(doc);
                              }}
                              className="rounded border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-800 hover:bg-slate-100"
                            >
                              {isViewing ? "Viewing" : "View PDF"}
                            </button>
                            <button
                              type="button"
                              onClick={() => void handleDeleteDocument(doc)}
                              disabled={
                                deletingDocId === doc.document_id ||
                                doc.processing_state === "pending" ||
                                doc.processing_state === "processing"
                              }
                              title={
                                doc.processing_state === "pending" ||
                                doc.processing_state === "processing"
                                  ? "Wait for processing to finish before deleting."
                                  : "Delete document"
                              }
                              className="rounded border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                            >
                              {deletingDocId === doc.document_id
                                ? "Deleting..."
                                : "Delete"}
                            </button>
                          </div>
                        </div>
                        {doc.error_message && (
                          <div
                            role="status"
                            className="mt-2 rounded border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-900"
                          >
                            <p>{doc.error_message}</p>
                            {indexingUnavailable && (
                              <p className="mt-0.5 text-amber-800">
                                Extracted text and chunks are stored locally, but
                                retrieval indexing is not configured yet (not
                                ready for QA).
                              </p>
                            )}
                          </div>
                        )}
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>

            {citationError && (
              <div className="mt-4">
                <ErrorBanner
                  title="Unable to open cited document"
                  message={citationError}
                />
              </div>
            )}

            {viewingDoc && (
              <PdfViewer
                workspaceId={selectedWorkspace.workspace_id}
                documentId={viewingDoc.document_id}
                documentVersion={viewingDoc.document_version}
                filename={viewingDoc.filename}
                pageJumpRequest={pageJumpRequest}
                onClose={() => {
                  setViewingDoc(null);
                  setPageJumpRequest(null);
                  setCitationError(null);
                }}
              />
            )}
          </div>

          <ConversationPanel
            key={selectedWorkspace.workspace_id}
            workspaceId={selectedWorkspace.workspace_id}
            documents={documents}
            onOpenCitation={handleOpenCitation}
          />
        </>
      )}
    </section>
  );
}
