import type {
  AnalyticsSummaryResponse,
  BenchmarksResponse,
  ChatRequest,
  ChatResponse,
  ChatSessionOut,
  DocumentDetailResponse,
  DocumentFilterParams,
  DocumentListResponse,
  DocumentReviewRequest,
  DocumentType,
  DocumentUploadResponse,
  HealthResponse,
  SessionDetailResponse,
  TokenIngestRequest,
} from "./types";

const envApiUrl = (process.env.NEXT_PUBLIC_API_URL ?? "").trim().replace(/\/+$/, "");
export const API_BASE_URL = envApiUrl || "/backend";

export class APIError extends Error {
  status: number;
  detail: string;
  errorType?: string;

  constructor(status: number, detail: string, errorType?: string) {
    super(detail);
    this.name = "APIError";
    this.status = status;
    this.detail = detail;
    this.errorType = errorType;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let resp: Response;
  try {
    resp = await fetch(url, {
      ...init,
      headers: {
        ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
        ...init?.headers,
      },
      cache: "no-store",
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Network connection failed";
    const hint =
      API_BASE_URL === "/backend"
        ? "the Next.js /backend proxy or FastAPI server on port 8000"
        : `backend at ${API_BASE_URL}`;
    throw new APIError(0, `Unable to reach ${hint}: ${msg}`);
  }

  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    let errorType: string | undefined;
    try {
      const payload = (await resp.json()) as {
        detail?: unknown;
        error_type?: string;
      };
      if (typeof payload.detail === "string") {
        detail = payload.detail;
      } else if (Array.isArray(payload.detail)) {
        detail = payload.detail
          .map((item) =>
            typeof item === "object" && item !== null && "msg" in item
              ? String((item as { msg: unknown }).msg)
              : JSON.stringify(item),
          )
          .join("; ");
      }
      errorType = payload.error_type;
    } catch {
      // Fall back cleanly when response body is not JSON
    }
    throw new APIError(resp.status, detail, errorType);
  }

  return (await resp.json()) as T;
}

export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function getAnalyticsSummary(): Promise<AnalyticsSummaryResponse> {
  return requestJson<AnalyticsSummaryResponse>("/api/analytics/summary");
}

export function listDocuments(params: DocumentFilterParams = {}): Promise<DocumentListResponse> {
  const query = new URLSearchParams();
  if (params.needs_review !== undefined) {
    query.set("needs_review", String(params.needs_review));
  }
  if (params.split) query.set("split", params.split);
  if (params.source) query.set("source", params.source);
  if (params.seller_name) query.set("seller_name", params.seller_name);
  if (params.anomaly_flag) query.set("anomaly_flag", params.anomaly_flag);
  if (params.currency) query.set("currency", params.currency);
  if (params.verification_status) query.set("verification_status", params.verification_status);
  if (params.search) query.set("search", params.search);
  if (params.limit !== undefined) query.set("limit", String(params.limit));
  if (params.offset !== undefined) query.set("offset", String(params.offset));
  const qs = query.toString();
  return requestJson<DocumentListResponse>(`/api/documents${qs ? `?${qs}` : ""}`);
}

export function getDocumentDetail(docId: string): Promise<DocumentDetailResponse> {
  return requestJson<DocumentDetailResponse>(`/api/documents/${encodeURIComponent(docId)}`);
}

export function getDocumentImageUrl(docId: string): string {
  return `${API_BASE_URL}/api/documents/${encodeURIComponent(docId)}/image`;
}

export function reviewDocument(
  docId: string,
  patch: DocumentReviewRequest,
): Promise<DocumentDetailResponse> {
  return requestJson<DocumentDetailResponse>(`/api/documents/${encodeURIComponent(docId)}/review`, {
    method: "PATCH",
    body: JSON.stringify(patch),
  });
}

export function deleteDocument(docId: string): Promise<{ deleted: boolean; doc_id: string }> {
  return requestJson<{ deleted: boolean; doc_id: string }>(
    `/api/documents/${encodeURIComponent(docId)}`,
    { method: "DELETE" },
  );
}

export function uploadDocument(
  file: File,
  modelName = "bilstm_crf",
  docType: DocumentType = "receipt",
): Promise<DocumentUploadResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("model_name", modelName);
  form.append("doc_type", docType);
  return requestJson<DocumentUploadResponse>("/api/documents/upload", {
    method: "POST",
    body: form,
  });
}

export function ingestTokens(payload: TokenIngestRequest): Promise<DocumentUploadResponse> {
  return requestJson<DocumentUploadResponse>("/api/documents/ingest-tokens", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function askChat(payload: ChatRequest): Promise<ChatResponse> {
  return requestJson<ChatResponse>("/api/chat", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listChatSessions(limit = 50): Promise<ChatSessionOut[]> {
  return requestJson<ChatSessionOut[]>(`/api/chat/sessions?limit=${limit}`);
}

export function createChatSession(title?: string | null): Promise<ChatSessionOut> {
  return requestJson<ChatSessionOut>("/api/chat/sessions", {
    method: "POST",
    body: JSON.stringify({ title: title ?? null }),
  });
}

export function getChatSessionDetail(sessionId: string): Promise<SessionDetailResponse> {
  return requestJson<SessionDetailResponse>(`/api/chat/sessions/${encodeURIComponent(sessionId)}`);
}

export function deleteChatSession(
  sessionId: string,
): Promise<{ deleted: boolean; session_id: string }> {
  return requestJson<{ deleted: boolean; session_id: string }>(
    `/api/chat/sessions/${encodeURIComponent(sessionId)}`,
    { method: "DELETE" },
  );
}

export function getBenchmarks(): Promise<BenchmarksResponse> {
  return requestJson<BenchmarksResponse>("/api/benchmarks");
}
