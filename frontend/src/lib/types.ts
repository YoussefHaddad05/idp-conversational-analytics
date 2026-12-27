export type DocumentType = "invoice" | "receipt" | "report";
export type VerificationStatus = "VERIFIED" | "UNVERIFIED";
export type DocumentLifecycleStatus = "processed" | "needs_review" | "verified" | "failed";
export type QueryIntent = "analytical" | "semantic" | "hybrid";
export type ChartType = "bar" | "line" | "area" | "pie" | "scatter" | "kpi" | "table";

export interface OCRStatus {
  available: boolean;
  backend: string | null;
  cache_dir: string | null;
  message: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  postgres_rw: boolean;
  postgres_ro: boolean;
  chroma_available: boolean;
  chroma_chunks: number;
  ocr: OCRStatus;
  available_ner_models: string[];
}

export interface TopStoreMetric {
  seller_name: string;
  receipt_count: number;
  total_spend: number;
  avg_total: number | null;
}

export interface DbSummaryMetrics {
  documents?: number;
  invoices?: number;
  line_items?: number;
  chat_sessions?: number;
  chat_messages?: number;
  receipt_ingestion_log?: number;
  splits?: Record<string, number>;
}

export interface ReconciliationStats {
  total_docs?: number;
  reconciled?: number;
  mismatched?: number;
  uncheckable?: number;
  needs_review?: number;
  verified?: number;
  unverified?: number;
  with_line_items?: number;
  avg_abs_reconciliation_diff?: number | null;
}

export interface AnalyticsSummaryResponse {
  db_summary: DbSummaryMetrics;
  reconciliation: ReconciliationStats;
  top_stores: TopStoreMetric[];
  anomaly_breakdown: Record<string, number>;
  currencies: Record<string, number>;
}

export interface LineItemOut {
  item_id: string;
  description: string;
  quantity: number | null;
  unit_price: number | null;
  line_total: number | null;
}

export interface LineItemPatch {
  description: string;
  quantity: number | string | null;
  unit_price: number | string | null;
  line_total: number | string | null;
}

export interface DocumentListItem {
  doc_id: string;
  sample_id: string | null;
  filename: string;
  doc_type: string;
  source: string;
  split: string | null;
  upload_timestamp: string;
  extraction_model: string | null;
  source_model: string | null;
  avg_confidence: number | null;
  needs_review: boolean;
  status: string;
  verification_status: string;
  anomaly_flags: string[];
  seller_name: string | null;
  invoice_date: string | null;
  total_amount: number | null;
  currency: string | null;
  math_reconciled: boolean | null;
}

export interface DocumentListResponse {
  items: DocumentListItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface DocumentDetailResponse {
  doc_id: string;
  sample_id: string | null;
  filename: string;
  doc_type: string;
  source: string;
  split: string | null;
  upload_timestamp: string;
  raw_text: string;
  summary: string | null;
  extraction_model: string | null;
  source_model: string | null;
  avg_confidence: number | null;
  needs_review: boolean;
  status: string;
  verification_status: string;
  ocr_recheck: string;
  anomaly_flags: string[];
  corrections: string[];
  field_confidences: Record<string, number>;
  invoice_number: string | null;
  seller_name: string | null;
  seller_address: string | null;
  seller_phone: string | null;
  seller_email: string | null;
  buyer_name: string | null;
  buyer_address: string | null;
  invoice_date: string | null;
  due_date: string | null;
  receipt_time: string | null;
  subtotal: number | null;
  tax_amount: number | null;
  tip_amount: number | null;
  discount_amount: number | null;
  total_amount: number | null;
  estimated_total: number | null;
  line_items_sum: number | null;
  reconciliation_diff: number | null;
  math_reconciled: boolean | null;
  currency: string | null;
  payment_terms: string | null;
  line_items: LineItemOut[];
  has_image: boolean;
}

export interface DocumentReviewRequest {
  invoice_number?: string | null;
  seller_name?: string | null;
  seller_address?: string | null;
  seller_phone?: string | null;
  seller_email?: string | null;
  buyer_name?: string | null;
  buyer_address?: string | null;
  invoice_date?: string | null;
  due_date?: string | null;
  receipt_time?: string | null;
  subtotal?: number | string | null;
  tax_amount?: number | string | null;
  tip_amount?: number | string | null;
  discount_amount?: number | string | null;
  total_amount?: number | string | null;
  currency?: string | null;
  payment_terms?: string | null;
  line_items?: LineItemPatch[] | null;
  verification_status?: VerificationStatus | null;
  needs_review?: boolean | null;
  status?: DocumentLifecycleStatus | null;
  correction_note?: string | null;
}

export interface DocumentUploadResponse {
  document: DocumentDetailResponse;
  model_used: string;
  message: string;
}

export interface TokenIngestRequest {
  tokens: string[];
  bboxes?: number[][] | null;
  ocr_confidences?: number[] | null;
  filename?: string;
  model_name?: string;
  doc_type?: DocumentType;
  sample_id?: string | null;
  split?: "train" | "val" | "test" | null;
}

export interface ChartSpec {
  chart_type: ChartType;
  title: string;
  x_column: string | null;
  y_columns: string[];
  aggregation_note: string | null;
  data: Array<Record<string, unknown>>;
}

export interface QueryRouteResult {
  intent: QueryIntent;
  confidence: number;
  reasoning: string;
  requires_chart: boolean;
  sql_subquery_hint: string | null;
  semantic_subquery_hint: string | null;
}

export interface Citation {
  doc_id: string;
  sample_id: string | null;
  seller_name: string | null;
  invoice_date: string | null;
  total_amount: number | null;
  snippet: string;
  score: number | null;
  source_type: "sql" | "rag" | "hybrid";
}

export interface ChatRequest {
  question: string;
  session_id?: string | null;
  top_k?: number;
  intent_override?: QueryIntent | null;
  include_sql?: boolean;
}

export interface ChatResponse {
  session_id: string;
  message_id: string | null;
  question: string;
  intent: QueryIntent;
  route: QueryRouteResult;
  answer: string;
  generated_sql: string | null;
  sql_rows: Array<Record<string, unknown>>;
  sql_row_count: number;
  sql_truncated: boolean;
  chart_spec: ChartSpec | null;
  citations: Citation[];
  retrieved_doc_ids: string[];
  llm_model: string | null;
  latency_ms: number;
  error: string | null;
}

export interface ChatSessionOut {
  session_id: string;
  title: string | null;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ChatMessageOut {
  message_id: string;
  session_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  routed_intent: QueryIntent | null;
  generated_sql: string | null;
  retrieved_doc_ids: string[];
  chart_spec: ChartSpec | null;
  created_at: string;
}

export interface SessionDetailResponse {
  session: ChatSessionOut;
  messages: ChatMessageOut[];
}

export interface EntityMetrics {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface BenchmarkModelOut {
  model_name: string;
  split_name: string;
  split_mode: string;
  num_docs: number;
  micro_precision: number;
  micro_recall: number;
  micro_f1: number;
  macro_f1: number;
  support_filtered_macro_f1: number;
  exact_match_doc_accuracy: number;
  avg_latency_ms: number | null;
  p95_latency_ms: number | null;
  param_count: number | null;
  checkpoint_size_mb: number | null;
  zero_support_entities: string[];
  per_entity: Record<string, EntityMetrics>;
}

export interface BenchmarksResponse {
  dataset: string;
  split_mode: string;
  models: BenchmarkModelOut[];
}

export interface DocumentFilterParams {
  needs_review?: boolean;
  split?: string;
  source?: string;
  seller_name?: string;
  anomaly_flag?: string;
  currency?: string;
  verification_status?: string;
  search?: string;
  limit?: number;
  offset?: number;
}
