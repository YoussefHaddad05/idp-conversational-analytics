"""Shared Pydantic v2 data contracts for DocuMind AI.

These schemas define the strict boundaries between:
1. Ingestion / OCR -> NER models (`DocumentTokens`)
2. NER post-processing / normalization -> PostgreSQL & ChromaDB (`ExtractedInvoice`)
3. Text-to-SQL & Analytics -> Frontend deterministic chart rendering (`ChartSpec`)
4. Conversational Query Router -> Execution Engines (`QueryRouteResult`)
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DocumentTokens(BaseModel):
    """Unified word-level token and 2D layout representation from WildReceipt or live ingestion."""

    model_config = ConfigDict(extra="forbid")

    doc_id: UUID = Field(default_factory=uuid4, description="Unique document identifier.")
    filename: str | None = Field(default=None, description="Original filename if uploaded.")
    source: Literal["wildreceipt", "upload"] = Field(
        default="upload",
        description="Origin of the document tokens.",
    )
    ingestion_mode: Literal["dataset", "digital_pdf", "ocr"] = Field(
        default="ocr",
        description="How tokens and bounding boxes were obtained.",
    )
    tokens: list[str] = Field(..., description="Reading-order sorted word tokens.")
    bboxes: list[list[int]] = Field(
        ...,
        description="Normalized [x0, y0, x1, y1] integer boxes in [0, 1000] coordinate space.",
    )
    ocr_confidences: list[float] | None = Field(
        default=None,
        description="Optional per-token OCR confidence scores in [0.0, 1.0].",
    )
    page_numbers: list[int] | None = Field(
        default=None,
        description="Optional 1-indexed page number per token for multi-page documents.",
    )
    image_path: str | None = Field(
        default=None,
        description="Optional path to rendered page image (used by LayoutLMv3).",
    )
    raw_text: str = Field(
        default="",
        description="Joined reading-order document text.",
    )

    @field_validator("bboxes")
    @classmethod
    def validate_bboxes(cls, bboxes: list[list[int]]) -> list[list[int]]:
        for box in bboxes:
            if len(box) != 4:
                raise ValueError(f"Each bbox must have exactly 4 coordinates, got {box}")
            x0, y0, x1, y1 = box
            if not all(0 <= coord <= 1000 for coord in box):
                raise ValueError(f"Bbox coordinates must be in [0, 1000], got {box}")
            if x0 > x1 or y0 > y1:
                raise ValueError(f"Invalid bbox ordering (min > max): {box}")
        return bboxes

    @model_validator(mode="after")
    def validate_parallel_lengths_and_text(self) -> DocumentTokens:
        n_tokens = len(self.tokens)
        if len(self.bboxes) != n_tokens:
            raise ValueError(
                f"tokens ({n_tokens}) and bboxes ({len(self.bboxes)}) must have equal length."
            )
        if self.ocr_confidences is not None and len(self.ocr_confidences) != n_tokens:
            raise ValueError("ocr_confidences length must match tokens length.")
        if self.page_numbers is not None and len(self.page_numbers) != n_tokens:
            raise ValueError("page_numbers length must match tokens length.")
        if not self.raw_text and self.tokens:
            self.raw_text = " ".join(self.tokens)
        return self


class ExtractedLineItem(BaseModel):
    """Normalized line-item entry extracted from an invoice."""

    model_config = ConfigDict(extra="forbid")

    description: str
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    line_total: Decimal | None = None


class ExtractedInvoice(BaseModel):
    """Deterministic post-processed invoice record ready for PostgreSQL & ChromaDB."""

    model_config = ConfigDict(extra="forbid")

    doc_id: UUID = Field(default_factory=uuid4)
    filename: str
    doc_type: Literal["invoice", "receipt", "report"] = "receipt"
    source: Literal["wildreceipt", "upload"] = "upload"
    upload_timestamp: datetime = Field(default_factory=datetime.utcnow)

    invoice_number: str | None = None
    seller_name: str | None = None
    seller_address: str | None = None
    seller_phone: str | None = None
    seller_email: str | None = None
    buyer_name: str | None = None
    buyer_address: str | None = None

    invoice_date: date | None = None
    due_date: date | None = None
    receipt_time: str | None = Field(default=None, max_length=32)

    subtotal: Decimal | None = None
    tax_amount: Decimal | None = None
    tip_amount: Decimal | None = None
    discount_amount: Decimal | None = None
    total_amount: Decimal | None = None
    currency: str | None = Field(default=None, max_length=10)
    payment_terms: str | None = None

    line_items: list[ExtractedLineItem] = Field(default_factory=list)
    raw_text: str = ""
    summary: str | None = None

    extraction_model: str = "layoutlmv3"
    field_confidences: dict[str, float] = Field(default_factory=dict)
    avg_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    needs_review: bool = False
    status: Literal["processed", "needs_review", "verified", "failed"] = "processed"


class ChartSpec(BaseModel):
    """Validated JSON chart specification rendered deterministically on the frontend."""

    model_config = ConfigDict(extra="forbid")

    chart_type: Literal["bar", "line", "area", "pie", "scatter", "kpi", "table"]
    title: str = Field(..., min_length=1, max_length=200)
    x_column: str | None = Field(
        default=None,
        description="Column name in `data` used for the X axis (optional for kpi/table).",
    )
    y_columns: list[str] = Field(
        default_factory=list,
        description="Numeric column name(s) in `data` plotted along Y.",
    )
    aggregation_note: str | None = Field(
        default=None,
        description="Short explanation of the grouping or aggregation applied.",
    )
    data: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Row records returned by the validated SQL query.",
    )

    @model_validator(mode="after")
    def validate_columns_exist_in_data(self) -> ChartSpec:
        if not self.data or self.chart_type in {"kpi", "table"}:
            return self
        available_cols = set(self.data[0].keys())
        if self.x_column and self.x_column not in available_cols:
            raise ValueError(
                f"x_column '{self.x_column}' missing from data columns {sorted(available_cols)}"
            )
        for y_col in self.y_columns:
            if y_col not in available_cols:
                raise ValueError(
                    f"y_column '{y_col}' missing from data columns {sorted(available_cols)}"
                )
        return self


class QueryRouteResult(BaseModel):
    """Output of the 3-way conversational analytics intent router."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal["analytical", "semantic", "hybrid"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str = Field(..., description="Brief justification for the selected route.")
    requires_chart: bool = Field(
        default=False,
        description="Whether an analytical/hybrid response benefits from a visual chart.",
    )
    sql_subquery_hint: str | None = Field(
        default=None,
        description="For hybrid queries, what structured filter/aggregation to compute first.",
    )
    semantic_subquery_hint: str | None = Field(
        default=None,
        description="For semantic/hybrid queries, what qualitative context to retrieve.",
    )


class Citation(BaseModel):
    """Source receipt/chunk citation returned alongside grounded conversational answers."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    sample_id: str | None = None
    seller_name: str | None = None
    invoice_date: str | None = None
    total_amount: float | None = None
    snippet: str = ""
    score: float | None = None
    source_type: Literal["sql", "rag", "hybrid"] = "rag"


class ChatMessageOut(BaseModel):
    """Persisted conversational turn returned from PostgreSQL chat history."""

    model_config = ConfigDict(extra="forbid")

    message_id: str
    session_id: str
    role: Literal["user", "assistant", "system"]
    content: str
    routed_intent: Literal["analytical", "semantic", "hybrid"] | None = None
    generated_sql: str | None = None
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    chart_spec: ChartSpec | None = None
    created_at: datetime


class ChatSessionOut(BaseModel):
    """Summary metadata for a persisted conversational analytics session."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    title: str | None = None
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ChatRequest(BaseModel):
    """Incoming conversational analytics query payload."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)
    session_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    intent_override: Literal["analytical", "semantic", "hybrid"] | None = None
    include_sql: bool = True


class ChatResponse(BaseModel):
    """Unified conversational analytics response across analytical, semantic, and hybrid tracks."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    message_id: str | None = None
    question: str
    intent: Literal["analytical", "semantic", "hybrid"]
    route: QueryRouteResult
    answer: str
    generated_sql: str | None = None
    sql_rows: list[dict[str, Any]] = Field(default_factory=list)
    sql_row_count: int = 0
    sql_truncated: bool = False
    chart_spec: ChartSpec | None = None
    citations: list[Citation] = Field(default_factory=list)
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    llm_model: str | None = None
    latency_ms: float = 0.0
    error: str | None = None


class LineItemOut(BaseModel):
    """Persisted invoice line item returned by document APIs."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    description: str
    quantity: float | None = None
    unit_price: float | None = None
    line_total: float | None = None


class LineItemPatch(BaseModel):
    """Editable line-item payload submitted during human-in-the-loop review."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(..., min_length=1)
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    line_total: Decimal | None = None


class DocumentListItem(BaseModel):
    """Paginated summary row for uploaded and seeded documents."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    sample_id: str | None = None
    filename: str
    doc_type: str
    source: str
    split: str | None = None
    upload_timestamp: datetime
    extraction_model: str | None = None
    source_model: str | None = None
    avg_confidence: float | None = None
    needs_review: bool = False
    status: str
    verification_status: str = "UNVERIFIED"
    anomaly_flags: list[str] = Field(default_factory=list)
    seller_name: str | None = None
    invoice_date: date | None = None
    total_amount: float | None = None
    currency: str | None = None
    math_reconciled: bool | None = None


class DocumentListResponse(BaseModel):
    """Paginated list of documents matching optional review/filter criteria."""

    model_config = ConfigDict(extra="forbid")

    items: list[DocumentListItem] = Field(default_factory=list)
    total: int = 0
    limit: int = 25
    offset: int = 0


class DocumentDetailResponse(BaseModel):
    """Full document, normalized invoice, audit trail, and line-item detail payload."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    sample_id: str | None = None
    filename: str
    doc_type: str
    source: str
    split: str | None = None
    upload_timestamp: datetime
    raw_text: str = ""
    summary: str | None = None
    extraction_model: str | None = None
    source_model: str | None = None
    avg_confidence: float | None = None
    needs_review: bool = False
    status: str
    verification_status: str = "UNVERIFIED"
    ocr_recheck: str = "NOT_REQUIRED"
    anomaly_flags: list[str] = Field(default_factory=list)
    corrections: list[str] = Field(default_factory=list)
    field_confidences: dict[str, float] = Field(default_factory=dict)

    invoice_number: str | None = None
    seller_name: str | None = None
    seller_address: str | None = None
    seller_phone: str | None = None
    seller_email: str | None = None
    buyer_name: str | None = None
    buyer_address: str | None = None
    invoice_date: date | None = None
    due_date: date | None = None
    receipt_time: str | None = None
    subtotal: float | None = None
    tax_amount: float | None = None
    tip_amount: float | None = None
    discount_amount: float | None = None
    total_amount: float | None = None
    estimated_total: float | None = None
    line_items_sum: float | None = None
    reconciliation_diff: float | None = None
    math_reconciled: bool | None = None
    currency: str | None = None
    payment_terms: str | None = None
    line_items: list[LineItemOut] = Field(default_factory=list)
    has_image: bool = False


class DocumentReviewRequest(BaseModel):
    """Human-in-the-loop correction payload for `PATCH /api/documents/{doc_id}/review`."""

    model_config = ConfigDict(extra="forbid")

    invoice_number: str | None = None
    seller_name: str | None = None
    seller_address: str | None = None
    seller_phone: str | None = None
    seller_email: str | None = None
    buyer_name: str | None = None
    buyer_address: str | None = None
    invoice_date: date | None = None
    due_date: date | None = None
    receipt_time: str | None = Field(default=None, max_length=32)
    subtotal: Decimal | None = None
    tax_amount: Decimal | None = None
    tip_amount: Decimal | None = None
    discount_amount: Decimal | None = None
    total_amount: Decimal | None = None
    currency: str | None = Field(default=None, max_length=10)
    payment_terms: str | None = None
    line_items: list[LineItemPatch] | None = None
    verification_status: Literal["VERIFIED", "UNVERIFIED"] | None = None
    needs_review: bool | None = None
    status: Literal["processed", "needs_review", "verified", "failed"] | None = None
    correction_note: str | None = None


class DocumentUploadResponse(BaseModel):
    """Response returned by file upload or token ingestion endpoints."""

    model_config = ConfigDict(extra="forbid")

    document: DocumentDetailResponse
    model_used: str
    message: str = "Document ingested successfully."


class TokenIngestRequest(BaseModel):
    """Pre-tokenized document payload for `POST /api/documents/ingest-tokens`."""

    model_config = ConfigDict(extra="forbid")

    tokens: list[str] = Field(..., min_length=1)
    bboxes: list[list[int]] | None = None
    ocr_confidences: list[float] | None = None
    filename: str = "tokenized_receipt.json"
    model_name: str = "bilstm_crf"
    doc_type: Literal["invoice", "receipt", "report"] = "receipt"
    sample_id: str | None = None
    split: Literal["train", "val", "test"] | None = None


class AnalyticsSummaryResponse(BaseModel):
    """High-level PostgreSQL summary, reconciliation metrics, and top store breakdown."""

    model_config = ConfigDict(extra="forbid")

    db_summary: dict[str, Any] = Field(default_factory=dict)
    reconciliation: dict[str, Any] = Field(default_factory=dict)
    top_stores: list[dict[str, Any]] = Field(default_factory=list)
    anomaly_breakdown: dict[str, int] = Field(default_factory=dict)
    currencies: dict[str, int] = Field(default_factory=dict)


class BenchmarkModelOut(BaseModel):
    """Summary and optional per-entity metrics for one benchmarked sequence model."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    split_name: str = "test"
    split_mode: str = "official"
    num_docs: int = 0
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    micro_f1: float = 0.0
    macro_f1: float = 0.0
    support_filtered_macro_f1: float = 0.0
    exact_match_doc_accuracy: float = 0.0
    avg_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    param_count: int | None = None
    checkpoint_size_mb: float | None = None
    zero_support_entities: list[str] = Field(default_factory=list)
    per_entity: dict[str, dict[str, Any]] = Field(default_factory=dict)


class BenchmarksResponse(BaseModel):
    """6-model NLP benchmark summary loaded from `reports/benchmark_summary.*` and metrics JSONs."""

    model_config = ConfigDict(extra="forbid")

    dataset: str = "wildreceipt"
    split_mode: str = "official"
    models: list[BenchmarkModelOut] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service readiness summary across PostgreSQL, ChromaDB, OCR, and NER checkpoints."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"] = "ok"
    postgres_rw: bool = False
    postgres_ro: bool = False
    chroma_available: bool = False
    chroma_chunks: int = 0
    ocr: dict[str, Any] = Field(default_factory=dict)
    available_ner_models: list[str] = Field(default_factory=list)
