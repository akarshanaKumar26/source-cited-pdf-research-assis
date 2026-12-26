"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { ErrorBanner, LoadingBanner } from "@/components/StatusStates";
import { ApiClientError, createApiClient } from "@/lib/api-client";
import { FRONTEND_CONFIG } from "@/lib/config";
import type {
  AnswerResponse,
  ConversationDetailResponse,
  ConversationMessageResponse,
  ConversationSummary,
  DocumentMetadata,
  ErrorResponse,
  EvidenceReference,
} from "@/types/contracts";

interface ConversationPanelProps {
  workspaceId: string;
  documents: DocumentMetadata[];
  onOpenCitation: (evidence: EvidenceReference) => void;
}

function appendUniqueMessage(
  messages: ConversationMessageResponse[],
  next: ConversationMessageResponse
): ConversationMessageResponse[] {
  if (messages.some((m) => m.message_id === next.message_id)) {
    return messages;
  }
  return [...messages, next];
}

function AnswerPayloadView({
  payload,
  documents,
  onOpenCitation,
}: {
  payload: AnswerResponse;
  documents: DocumentMetadata[];
  onOpenCitation: (evidence: EvidenceReference) => void;
}) {
  const supportedCount = payload.verifications.filter(
    (v) => v.state === "supported"
  ).length;
  const contradictedCount = payload.verifications.filter(
    (v) => v.state === "contradicted"
  ).length;
  const insufficientCount = payload.verifications.filter(
    (v) => v.state === "insufficient"
  ).length;
  const verifierFailed = payload.verifications.some((v) => v.verifier_failed);

  const outcomeClass =
    payload.answer_outcome === "abstained"
      ? "border-amber-300 bg-amber-50 text-amber-900"
      : payload.answer_outcome === "partially_answered"
        ? "border-sky-300 bg-sky-50 text-sky-900"
        : "border-emerald-300 bg-emerald-50 text-emerald-900";

  return (
    <div className="mt-2 space-y-2 rounded-md border border-slate-200 bg-white p-3 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <span
          className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${outcomeClass}`}
        >
          {payload.answer_outcome}
        </span>
        {payload.abstained && (
          <span className="text-[11px] font-medium text-amber-800">
            Abstained
            {payload.abstention_reason ? ` (${payload.abstention_reason})` : ""}
          </span>
        )}
        <span className="text-[11px] text-slate-500">
          Verified: {supportedCount} supported, {contradictedCount} contradicted,{" "}
          {insufficientCount} insufficient
          {verifierFailed ? " (verifier failed)" : ""}
        </span>
      </div>

      {payload.abstained && payload.abstention_detail && (
        <p className="text-xs text-amber-900">{payload.abstention_detail}</p>
      )}

      {payload.answer_text && (
        <p className="whitespace-pre-wrap text-xs text-slate-900">
          {payload.answer_text}
        </p>
      )}

      {payload.citations.length > 0 && (
        <div className="space-y-1.5 border-t border-slate-100 pt-2">
          <p className="text-[11px] font-semibold text-slate-700">Citations</p>
          <ul className="space-y-1.5">
            {payload.citations.map((citation) => {
              const matchedDoc = documents.find(
                (d) => d.document_id === citation.evidence.document_id
              );
              const docLabel = matchedDoc
                ? matchedDoc.filename
                : citation.evidence.document_id;
              return (
                <li
                  key={`${citation.claim_id}-${citation.citation_index}-${citation.evidence.evidence_id}`}
                >
                  <button
                    type="button"
                    onClick={() => onOpenCitation(citation.evidence)}
                    className="w-full rounded border border-slate-200 bg-slate-50 p-2 text-left transition hover:border-slate-400 hover:bg-slate-100"
                  >
                    <div className="flex flex-wrap items-center gap-2 text-[11px] font-medium text-slate-800">
                      <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-white">
                        [{citation.citation_index}]
                      </span>
                      <span className="truncate">{docLabel}</span>
                      <span className="font-mono text-slate-500">
                        v{citation.evidence.document_version} • p.{" "}
                        {citation.evidence.page_number}
                      </span>
                    </div>
                    <p className="mt-1 line-clamp-3 text-[11px] text-slate-600">
                      {citation.evidence.original_text}
                    </p>
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </div>
  );
}

export function ConversationPanel({
  workspaceId,
  documents,
  onOpenCitation,
}: ConversationPanelProps) {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [selectedConversationId, setSelectedConversationId] = useState<
    string | null
  >(null);
  const [activeConversation, setActiveConversation] =
    useState<ConversationDetailResponse | null>(null);

  const [listLoading, setListLoading] = useState(true);
  const [listError, setListError] = useState<string | null>(null);
  const [listStructuredError, setListStructuredError] =
    useState<ErrorResponse | null>(null);

  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [detailStructuredError, setDetailStructuredError] =
    useState<ErrorResponse | null>(null);

  const [titleInput, setTitleInput] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [createStructuredError, setCreateStructuredError] =
    useState<ErrorResponse | null>(null);

  const [deletingId, setDeletingId] = useState<string | null>(null);

  const [questionInput, setQuestionInput] = useState("");
  const [submittingQuestion, setSubmittingQuestion] = useState(false);
  const [questionError, setQuestionError] = useState<string | null>(null);
  const [questionStructuredError, setQuestionStructuredError] =
    useState<ErrorResponse | null>(null);

  const [qaNotice, setQaNotice] = useState<{
    savedMessageId: string;
    qaError: ErrorResponse | null;
  } | null>(null);

  const mountedRef = useRef(true);
  const workspaceIdRef = useRef(workspaceId);
  const selectedConvIdRef = useRef<string | null>(selectedConversationId);
  const conversationsRef = useRef<ConversationSummary[]>(conversations);
  const listReqSeqRef = useRef(0);
  const detailReqSeqRef = useRef(0);

  workspaceIdRef.current = workspaceId;
  selectedConvIdRef.current = selectedConversationId;
  conversationsRef.current = conversations;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      listReqSeqRef.current += 1;
      detailReqSeqRef.current += 1;
    };
  }, []);

  const loadConversations = useCallback(async (targetWorkspaceId: string) => {
    const requestId = ++listReqSeqRef.current;
    setListLoading(true);
    setListError(null);
    setListStructuredError(null);
    try {
      const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
      const res = await client.listConversations(targetWorkspaceId);
      if (
        !mountedRef.current ||
        requestId !== listReqSeqRef.current ||
        workspaceIdRef.current !== targetWorkspaceId
      ) {
        return;
      }
      setConversations(res.conversations);
      setSelectedConversationId((prev) => {
        if (prev && res.conversations.some((c) => c.conversation_id === prev)) {
          return prev;
        }
        return res.conversations[0]?.conversation_id ?? null;
      });
    } catch (err) {
      if (
        !mountedRef.current ||
        requestId !== listReqSeqRef.current ||
        workspaceIdRef.current !== targetWorkspaceId
      ) {
        return;
      }
      if (err instanceof ApiClientError) {
        setListError(err.message);
        setListStructuredError(err.errorResponse);
      } else {
        setListError(
          err instanceof Error ? err.message : "Failed to load conversations."
        );
      }
    } finally {
      if (
        mountedRef.current &&
        requestId === listReqSeqRef.current &&
        workspaceIdRef.current === targetWorkspaceId
      ) {
        setListLoading(false);
      }
    }
  }, []);

  const loadConversationDetail = useCallback(
    async (targetWorkspaceId: string, targetConversationId: string) => {
      const requestId = ++detailReqSeqRef.current;
      setDetailLoading(true);
      setDetailError(null);
      setDetailStructuredError(null);
      try {
        const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
        const detail = await client.getConversation(
          targetWorkspaceId,
          targetConversationId
        );
        if (
          !mountedRef.current ||
          requestId !== detailReqSeqRef.current ||
          workspaceIdRef.current !== targetWorkspaceId ||
          selectedConvIdRef.current !== targetConversationId
        ) {
          return;
        }
        setActiveConversation(detail);
      } catch (err) {
        if (
          !mountedRef.current ||
          requestId !== detailReqSeqRef.current ||
          workspaceIdRef.current !== targetWorkspaceId ||
          selectedConvIdRef.current !== targetConversationId
        ) {
          return;
        }
        if (err instanceof ApiClientError) {
          setDetailError(err.message);
          setDetailStructuredError(err.errorResponse);
        } else {
          setDetailError(
            err instanceof Error
              ? err.message
              : "Failed to load conversation details."
          );
        }
      } finally {
        if (
          mountedRef.current &&
          requestId === detailReqSeqRef.current &&
          workspaceIdRef.current === targetWorkspaceId &&
          selectedConvIdRef.current === targetConversationId
        ) {
          setDetailLoading(false);
        }
      }
    },
    []
  );

  useEffect(() => {
    listReqSeqRef.current += 1;
    detailReqSeqRef.current += 1;
    setConversations([]);
    setSelectedConversationId(null);
    setActiveConversation(null);
    setSubmittingQuestion(false);
    setQaNotice(null);
    setQuestionError(null);
    setQuestionStructuredError(null);
    setCreateError(null);
    setCreateStructuredError(null);
    void loadConversations(workspaceId);
  }, [workspaceId, loadConversations]);

  useEffect(() => {
    detailReqSeqRef.current += 1;
    setActiveConversation(null);
    setDetailError(null);
    setDetailStructuredError(null);
    setSubmittingQuestion(false);
    setQaNotice(null);
    setQuestionError(null);
    setQuestionStructuredError(null);
    if (selectedConversationId) {
      void loadConversationDetail(workspaceId, selectedConversationId);
    } else {
      setDetailLoading(false);
    }
  }, [workspaceId, selectedConversationId, loadConversationDetail]);

  const handleCreateConversation = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = titleInput.trim();
    if (!cleaned) return;
    const targetWorkspaceId = workspaceId;
    setCreating(true);
    setCreateError(null);
    setCreateStructuredError(null);
    try {
      const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
      const created = await client.createConversation(targetWorkspaceId, {
        title: cleaned,
      });
      if (!mountedRef.current || workspaceIdRef.current !== targetWorkspaceId) {
        return;
      }
      setTitleInput("");
      setConversations((prev) => [created, ...prev]);
      setSelectedConversationId(created.conversation_id);
    } catch (err) {
      if (!mountedRef.current || workspaceIdRef.current !== targetWorkspaceId) {
        return;
      }
      if (err instanceof ApiClientError) {
        setCreateError(err.message);
        setCreateStructuredError(err.errorResponse);
      } else {
        setCreateError(
          err instanceof Error
            ? err.message
            : "Failed to create conversation."
        );
      }
    } finally {
      if (mountedRef.current && workspaceIdRef.current === targetWorkspaceId) {
        setCreating(false);
      }
    }
  };

  const handleDeleteConversation = async (conversationId: string) => {
    const targetWorkspaceId = workspaceId;
    setDeletingId(conversationId);
    setListError(null);
    setListStructuredError(null);
    try {
      const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
      await client.deleteConversation(targetWorkspaceId, conversationId);
      if (!mountedRef.current || workspaceIdRef.current !== targetWorkspaceId) {
        return;
      }
      const remaining = conversationsRef.current.filter(
        (c) => c.conversation_id !== conversationId
      );
      setConversations((prev) =>
        prev.filter((c) => c.conversation_id !== conversationId)
      );
      if (selectedConvIdRef.current === conversationId) {
        detailReqSeqRef.current += 1;
        setSelectedConversationId(remaining[0]?.conversation_id ?? null);
      }
    } catch (err) {
      if (!mountedRef.current || workspaceIdRef.current !== targetWorkspaceId) {
        return;
      }
      if (err instanceof ApiClientError) {
        setListError(err.message);
        setListStructuredError(err.errorResponse);
      } else {
        setListError(
          err instanceof Error
            ? err.message
            : "Failed to delete conversation."
        );
      }
    } finally {
      if (mountedRef.current && workspaceIdRef.current === targetWorkspaceId) {
        setDeletingId((curr) => (curr === conversationId ? null : curr));
      }
    }
  };

  const handleSubmitQuestion = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = questionInput.trim();
    if (!cleaned || !selectedConversationId) return;
    const targetWorkspaceId = workspaceId;
    const targetConversationId = selectedConversationId;
    setSubmittingQuestion(true);
    setQuestionError(null);
    setQuestionStructuredError(null);
    setQaNotice(null);
    try {
      const client = createApiClient(FRONTEND_CONFIG.defaultPrivacyMode);
      const res = await client.submitConversationMessage(
        targetWorkspaceId,
        targetConversationId,
        { content: cleaned }
      );
      if (!mountedRef.current || workspaceIdRef.current !== targetWorkspaceId) {
        return;
      }
      const latestTimestamp =
        res.assistant_message?.created_at ?? res.user_message.created_at;
      setConversations((prev) =>
        prev.map((c) =>
          c.conversation_id === targetConversationId
            ? { ...c, updated_at: latestTimestamp }
            : c
        )
      );
      if (selectedConvIdRef.current !== targetConversationId) {
        return;
      }
      setQuestionInput("");
      setActiveConversation((prev) => {
        if (!prev || prev.conversation_id !== targetConversationId) {
          return prev;
        }
        let nextMessages = appendUniqueMessage(prev.messages, res.user_message);
        if (res.assistant_message) {
          nextMessages = appendUniqueMessage(nextMessages, res.assistant_message);
        }
        return {
          ...prev,
          updated_at: latestTimestamp,
          messages: nextMessages,
        };
      });
      if (!res.qa_available) {
        setQaNotice({
          savedMessageId: res.user_message.message_id,
          qaError: res.qa_error,
        });
      }
    } catch (err) {
      if (
        !mountedRef.current ||
        workspaceIdRef.current !== targetWorkspaceId ||
        selectedConvIdRef.current !== targetConversationId
      ) {
        return;
      }
      if (err instanceof ApiClientError) {
        setQuestionError(err.message);
        setQuestionStructuredError(err.errorResponse);
      } else {
        setQuestionError(
          err instanceof Error ? err.message : "Failed to submit question."
        );
      }
    } finally {
      if (
        mountedRef.current &&
        workspaceIdRef.current === targetWorkspaceId &&
        selectedConvIdRef.current === targetConversationId
      ) {
        setSubmittingQuestion(false);
      }
    }
  };

  return (
    <div className="mt-5 border-t border-slate-100 pt-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-900">
          Research Conversations
        </h3>
        <button
          type="button"
          onClick={() => void loadConversations(workspaceId)}
          className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          Refresh Conversations
        </button>
      </div>

      <form
        onSubmit={(e) => void handleCreateConversation(e)}
        className="mt-3 flex flex-wrap items-center gap-2"
      >
        <input
          type="text"
          value={titleInput}
          onChange={(e) => setTitleInput(e.target.value)}
          placeholder="New conversation title"
          aria-label="New conversation title"
          maxLength={160}
          className="min-w-48 flex-1 rounded-md border border-slate-300 px-3 py-1.5 text-xs text-slate-900 focus:border-slate-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={creating || !titleInput.trim()}
          className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
        >
          {creating ? "Creating..." : "New Conversation"}
        </button>
      </form>

      {createError && (
        <div className="mt-3">
          <ErrorBanner
            title="Failed to create conversation"
            message={createError}
            error={createStructuredError}
          />
        </div>
      )}

      {listError && (
        <div className="mt-3 space-y-2">
          <ErrorBanner
            title="Conversation list error"
            message={listError}
            error={listStructuredError}
          />
          <button
            type="button"
            onClick={() => void loadConversations(workspaceId)}
            className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
          >
            Retry
          </button>
        </div>
      )}

      <div className="mt-3 grid gap-4 lg:grid-cols-3">
        <div className="space-y-2 lg:col-span-1">
          {listLoading ? (
            <LoadingBanner label="Loading conversations..." />
          ) : conversations.length === 0 ? (
            <p className="rounded-md border border-dashed border-slate-200 p-3 text-xs text-slate-500">
              No research conversations in this workspace yet.
            </p>
          ) : (
            <ul className="space-y-2">
              {conversations.map((conv) => {
                const isSelected = conv.conversation_id === selectedConversationId;
                return (
                  <li
                    key={conv.conversation_id}
                    className={`rounded-md border p-2.5 text-xs ${
                      isSelected
                        ? "border-slate-900 bg-slate-50"
                        : "border-slate-200 bg-white"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => setSelectedConversationId(conv.conversation_id)}
                      className="w-full text-left"
                    >
                      <p className="truncate font-medium text-slate-900">
                        {conv.title}
                      </p>
                      <p className="mt-0.5 font-mono text-[10px] text-slate-500">
                        {new Date(conv.updated_at).toLocaleString()}
                      </p>
                    </button>
                    <div className="mt-2 flex justify-end">
                      <button
                        type="button"
                        onClick={() =>
                          void handleDeleteConversation(conv.conversation_id)
                        }
                        disabled={deletingId === conv.conversation_id}
                        className="rounded border border-slate-300 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                      >
                        {deletingId === conv.conversation_id
                          ? "Deleting..."
                          : "Delete"}
                      </button>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <div className="rounded-md border border-slate-200 bg-slate-50 p-3 lg:col-span-2">
          {!selectedConversationId ? (
            <p className="text-xs text-slate-500">
              Select or create a conversation to view messages and submit questions.
            </p>
          ) : detailLoading ? (
            <LoadingBanner label="Loading conversation messages..." />
          ) : detailError ? (
            <div className="space-y-2">
              <ErrorBanner
                title="Failed to load conversation"
                message={detailError}
                error={detailStructuredError}
              />
              <button
                type="button"
                onClick={() =>
                  void loadConversationDetail(workspaceId, selectedConversationId)
                }
                className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
              >
                Retry
              </button>
            </div>
          ) : activeConversation ? (
            <div className="space-y-3">
              <div className="border-b border-slate-200 pb-2">
                <h4 className="text-xs font-semibold text-slate-900">
                  {activeConversation.title}
                </h4>
                <p className="font-mono text-[10px] text-slate-500">
                  {activeConversation.conversation_id}
                </p>
              </div>

              {activeConversation.messages.length === 0 ? (
                <p className="rounded border border-dashed border-slate-200 bg-white p-3 text-xs text-slate-500">
                  No messages yet. Submit a research question below.
                </p>
              ) : (
                <ul className="space-y-2">
                  {activeConversation.messages.map((msg) => (
                    <li
                      key={msg.message_id}
                      className={`rounded-md border p-2.5 text-xs ${
                        msg.role === "user"
                          ? "border-slate-300 bg-white"
                          : "border-slate-200 bg-slate-100"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 text-[10px] text-slate-500">
                        <span className="font-semibold uppercase tracking-wide text-slate-700">
                          {msg.role}
                        </span>
                        <span className="font-mono">
                          {new Date(msg.created_at).toLocaleString()}
                        </span>
                      </div>
                      <p className="mt-1 whitespace-pre-wrap text-xs text-slate-900">
                        {msg.content}
                      </p>
                      {msg.answer_payload && (
                        <AnswerPayloadView
                          payload={msg.answer_payload}
                          documents={documents}
                          onOpenCitation={onOpenCitation}
                        />
                      )}
                    </li>
                  ))}
                </ul>
              )}

              {qaNotice && (
                <div
                  role="status"
                  aria-live="polite"
                  className="rounded-md border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900"
                >
                  <p className="font-medium">
                    Question saved — live question answering is unavailable.
                  </p>
                  <p className="mt-1 text-[11px] text-amber-800">
                    Your question ({qaNotice.savedMessageId}) has been persisted to
                    this conversation. No assistant response or citations were
                    generated.
                  </p>
                  {qaNotice.qaError && (
                    <p className="mt-1 font-mono text-[11px] text-amber-800">
                      {qaNotice.qaError.error_code}: {qaNotice.qaError.message}
                    </p>
                  )}
                </div>
              )}

              {questionError && (
                <ErrorBanner
                  title="Failed to submit question"
                  message={questionError}
                  error={questionStructuredError}
                />
              )}

              <form
                onSubmit={(e) => void handleSubmitQuestion(e)}
                className="space-y-2 border-t border-slate-200 pt-3"
              >
                <textarea
                  value={questionInput}
                  onChange={(e) => setQuestionInput(e.target.value)}
                  placeholder="Ask a research question about documents in this workspace..."
                  aria-label="Research question"
                  rows={2}
                  maxLength={16000}
                  className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-slate-500 focus:outline-none"
                />
                <div className="flex items-center justify-end gap-2">
                  <button
                    type="submit"
                    disabled={submittingQuestion || !questionInput.trim()}
                    className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
                  >
                    {submittingQuestion ? "Submitting..." : "Submit Question"}
                  </button>
                </div>
              </form>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
