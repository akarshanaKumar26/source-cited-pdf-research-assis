import { resolveApiBaseUrl } from "@/lib/config";
import type {
  AnswerResponse,
  ConversationCreateRequest,
  ConversationDetailResponse,
  ConversationListResponse,
  ConversationQuestionSubmitRequest,
  ConversationQuestionSubmitResponse,
  ConversationSummary,
  DocumentListResponse,
  DocumentUploadResponse,
  ErrorResponse,
  ProcessingJob,
  QuestionRequest,
  WorkspaceCreateRequest,
  WorkspaceListResponse,
  WorkspacePrivacyMode,
  WorkspaceResponse,
  WorkspaceUpdateRequest,
} from "@/types/contracts";

export interface HealthPayload {
  status: string;
  service: string;
  version: string;
}

export interface CapabilityStatus {
  implemented: boolean;
  status: string;
}

export interface StatusPayload {
  service: string;
  version: string;
  environment: string;
  phase: string;
  default_privacy_mode: WorkspacePrivacyMode;
  intelligence_provider: string;
  intelligence_is_mock: boolean;
  capabilities: Record<string, CapabilityStatus>;
}

export interface RuntimeBoundaryPayload {
  phase: string;
  runtime_mode: WorkspacePrivacyMode;
  default_privacy_mode: WorkspacePrivacyMode;
  local_runtime_url: string;
  cloud_api_configured: boolean;
  intelligence_provider: string;
  intelligence_is_mock: boolean;
  intelligence_status: string;
}

interface LocalSessionBootstrapPayload {
  token: string;
  token_type: "Bearer";
  expires_at: string;
  ttl_seconds: number;
}

export class ApiClientError extends Error {
  readonly status: number;
  readonly errorResponse: ErrorResponse | null;

  constructor(
    message: string,
    status: number,
    errorResponse: ErrorResponse | null = null
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.errorResponse = errorResponse;
  }
}

// Ephemeral per-tab in-memory token store keyed by baseUrl (never logged or placed in URLs).
const localSessionTokens = new Map<string, string>();
const inFlightSessionRequests = new Map<string, Promise<string>>();

async function requestJson<T>(
  baseUrl: string,
  path: string,
  init?: RequestInit
): Promise<T> {
  const isFormData =
    typeof FormData !== "undefined" && init?.body instanceof FormData;
  const headers: Record<string, string> = {
    ...(isFormData ? {} : { "Content-Type": "application/json" }),
    ...((init?.headers as Record<string, string> | undefined) ?? {}),
  };
  const response = await fetch(`${baseUrl}${path}`, {
    cache: "no-store",
    ...init,
    headers,
  });

  if (!response.ok) {
    let parsedError: ErrorResponse | null = null;
    try {
      const body = (await response.json()) as Partial<ErrorResponse>;
      if (
        body &&
        typeof body.error_code === "string" &&
        typeof body.message === "string"
      ) {
        parsedError = body as ErrorResponse;
      }
    } catch {
      parsedError = null;
    }
    throw new ApiClientError(
      parsedError?.message ?? `Request failed with HTTP ${response.status}`,
      response.status,
      parsedError
    );
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

async function ensureLocalSessionToken(baseUrl: string): Promise<string> {
  const existing = localSessionTokens.get(baseUrl);
  if (existing) {
    return existing;
  }
  const inFlight = inFlightSessionRequests.get(baseUrl);
  if (inFlight) {
    return inFlight;
  }
  const promise = requestJson<LocalSessionBootstrapPayload>(
    baseUrl,
    "/api/v1/auth/local-session",
    { method: "POST" }
  )
    .then((session) => {
      localSessionTokens.set(baseUrl, session.token);
      return session.token;
    })
    .finally(() => {
      inFlightSessionRequests.delete(baseUrl);
    });
  inFlightSessionRequests.set(baseUrl, promise);
  return promise;
}

async function requestAuthenticatedJson<T>(
  baseUrl: string,
  path: string,
  init?: RequestInit
): Promise<T> {
  const token = await ensureLocalSessionToken(baseUrl);
  try {
    return await requestJson<T>(baseUrl, path, {
      ...init,
      headers: {
        ...(init?.headers ?? {}),
        Authorization: `Bearer ${token}`,
      },
    });
  } catch (err) {
    if (
      err instanceof ApiClientError &&
      err.status === 401 &&
      (err.errorResponse?.error_code === "EXPIRED_SESSION_TOKEN" ||
        err.errorResponse?.error_code === "INVALID_SESSION_TOKEN")
    ) {
      localSessionTokens.delete(baseUrl);
      const refreshed = await ensureLocalSessionToken(baseUrl);
      return requestJson<T>(baseUrl, path, {
        ...init,
        headers: {
          ...(init?.headers ?? {}),
          Authorization: `Bearer ${refreshed}`,
        },
      });
    }
    throw err;
  }
}

async function requestAuthenticatedBinary(
  baseUrl: string,
  path: string
): Promise<ArrayBuffer> {
  const fetchWithToken = async (token: string) =>
    fetch(`${baseUrl}${path}`, {
      cache: "no-store",
      headers: {
        Authorization: `Bearer ${token}`,
      },
    });

  let token = await ensureLocalSessionToken(baseUrl);
  let response = await fetchWithToken(token);

  if (response.status === 401) {
    let errorCode: string | undefined;
    try {
      const errBody = (await response.clone().json()) as Partial<ErrorResponse>;
      errorCode = errBody.error_code;
    } catch {
      errorCode = undefined;
    }
    if (
      errorCode === "EXPIRED_SESSION_TOKEN" ||
      errorCode === "INVALID_SESSION_TOKEN"
    ) {
      localSessionTokens.delete(baseUrl);
      token = await ensureLocalSessionToken(baseUrl);
      response = await fetchWithToken(token);
    }
  }

  if (!response.ok) {
    let parsedError: ErrorResponse | null = null;
    try {
      const body = (await response.json()) as Partial<ErrorResponse>;
      if (
        body &&
        typeof body.error_code === "string" &&
        typeof body.message === "string"
      ) {
        parsedError = body as ErrorResponse;
      }
    } catch {
      parsedError = null;
    }
    throw new ApiClientError(
      parsedError?.message ?? `Request failed with HTTP ${response.status}`,
      response.status,
      parsedError
    );
  }

  return response.arrayBuffer();
}

export function createApiClient(
  privacyMode: WorkspacePrivacyMode = "local_private"
) {
  const baseUrl = resolveApiBaseUrl(privacyMode);

  return {
    baseUrl,
    getHealth: () => requestJson<HealthPayload>(baseUrl, "/health"),
    getStatus: () => requestJson<StatusPayload>(baseUrl, "/api/v1/status"),
    getRuntimeBoundary: () =>
      requestJson<RuntimeBoundaryPayload>(baseUrl, "/api/v1/runtime/boundary"),
    previewQuestion: (payload: QuestionRequest) =>
      requestJson<AnswerResponse>(baseUrl, "/api/v1/questions/preview", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    listWorkspaces: () =>
      requestAuthenticatedJson<WorkspaceListResponse>(
        baseUrl,
        "/api/v1/workspaces"
      ),
    createWorkspace: (payload: WorkspaceCreateRequest) =>
      requestAuthenticatedJson<WorkspaceResponse>(
        baseUrl,
        "/api/v1/workspaces",
        {
          method: "POST",
          body: JSON.stringify(payload),
        }
      ),
    getWorkspace: (workspaceId: string) =>
      requestAuthenticatedJson<WorkspaceResponse>(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}`
      ),
    updateWorkspace: (workspaceId: string, payload: WorkspaceUpdateRequest) =>
      requestAuthenticatedJson<WorkspaceResponse>(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}`,
        {
          method: "PATCH",
          body: JSON.stringify(payload),
        }
      ),
    listDocuments: (workspaceId: string) =>
      requestAuthenticatedJson<DocumentListResponse>(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/documents`
      ),
    uploadDocument: (workspaceId: string, file: File) => {
      const formData = new FormData();
      formData.append("file", file);
      return requestAuthenticatedJson<DocumentUploadResponse>(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/documents`,
        {
          method: "POST",
          body: formData,
        }
      );
    },
    fetchDocumentBytes: (workspaceId: string, documentId: string) =>
      requestAuthenticatedBinary(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(documentId)}/content`
      ),
    getJob: (workspaceId: string, jobId: string) =>
      requestAuthenticatedJson<ProcessingJob>(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/jobs/${encodeURIComponent(jobId)}`
      ),
    deleteDocument: (workspaceId: string, documentId: string) =>
      requestAuthenticatedJson<void>(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(documentId)}`,
        {
          method: "DELETE",
        }
      ),
    listConversations: (workspaceId: string) =>
      requestAuthenticatedJson<ConversationListResponse>(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/conversations`
      ),
    createConversation: (
      workspaceId: string,
      payload: ConversationCreateRequest
    ) =>
      requestAuthenticatedJson<ConversationSummary>(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/conversations`,
        {
          method: "POST",
          body: JSON.stringify(payload),
        }
      ),
    getConversation: (workspaceId: string, conversationId: string) =>
      requestAuthenticatedJson<ConversationDetailResponse>(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/conversations/${encodeURIComponent(conversationId)}`
      ),
    deleteConversation: (workspaceId: string, conversationId: string) =>
      requestAuthenticatedJson<void>(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/conversations/${encodeURIComponent(conversationId)}`,
        {
          method: "DELETE",
        }
      ),
    submitConversationMessage: (
      workspaceId: string,
      conversationId: string,
      payload: ConversationQuestionSubmitRequest
    ) =>
      requestAuthenticatedJson<ConversationQuestionSubmitResponse>(
        baseUrl,
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/conversations/${encodeURIComponent(conversationId)}/messages`,
        {
          method: "POST",
          body: JSON.stringify(payload),
        }
      ),
  };
}
