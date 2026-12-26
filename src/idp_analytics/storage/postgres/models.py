"""SQLAlchemy 2.0 declarative ORM models aligned with scripts/init_postgres.sql."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

PORTABLE_JSON = JSON().with_variant(JSONB, "postgresql")


class Base(DeclarativeBase):
    """Declarative base for all PostgreSQL storage models."""


class Document(Base):
    """Root ingested document record keyed identically to ChromaDB `doc_id`."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("doc_type IN ('invoice', 'receipt', 'report')", name="ck_documents_doc_type"),
        CheckConstraint("source IN ('wildreceipt', 'upload')", name="ck_documents_source"),
        CheckConstraint(
            "split IS NULL OR split IN ('train', 'val', 'test')",
            name="ck_documents_split",
        ),
        CheckConstraint(
            "verification_status IN ('VERIFIED', 'UNVERIFIED')",
            name="ck_documents_verification_status",
        ),
        CheckConstraint(
            "ocr_recheck IN ('NOT_REQUIRED', 'UNAVAILABLE', 'FAILED', 'COMPLETED')",
            name="ck_documents_ocr_recheck",
        ),
        Index("idx_documents_sample_id", "sample_id"),
        Index("idx_documents_doc_type", "doc_type"),
        Index("idx_documents_split", "split"),
        Index("idx_documents_needs_review", "needs_review"),
        Index("idx_documents_verification_status", "verification_status"),
    )

    doc_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    sample_id: Mapped[str | None] = mapped_column(String(128), unique=True, nullable=True)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    doc_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    split: Mapped[str | None] = mapped_column(String(32), nullable=True)
    upload_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    raw_text: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    extraction_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    avg_confidence: Mapped[float | None] = mapped_column(Double, nullable=True)
    needs_review: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default="false",
    )
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="processed",
        server_default="processed",
    )
    verification_status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="UNVERIFIED",
        server_default="UNVERIFIED",
    )
    ocr_recheck: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="NOT_REQUIRED",
        server_default="NOT_REQUIRED",
    )
    anomaly_flags: Mapped[list[str]] = mapped_column(
        PORTABLE_JSON,
        nullable=False,
        default=list,
    )
    corrections: Mapped[list[str]] = mapped_column(
        PORTABLE_JSON,
        nullable=False,
        default=list,
    )
    field_confidences: Mapped[dict[str, float]] = mapped_column(
        PORTABLE_JSON,
        nullable=False,
        default=dict,
    )
    original_spans: Mapped[list[dict[str, Any]]] = mapped_column(
        PORTABLE_JSON,
        nullable=False,
        default=list,
    )
    candidates: Mapped[list[dict[str, Any]]] = mapped_column(
        PORTABLE_JSON,
        nullable=False,
        default=list,
    )

    invoice: Mapped[Invoice | None] = relationship(
        back_populates="document",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    line_items: Mapped[list[LineItem]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Invoice(Base):
    """Normalized header and arithmetic reconciliation fields per document."""

    __tablename__ = "invoices"
    __table_args__ = (
        Index("idx_invoices_invoice_date", "invoice_date"),
        Index("idx_invoices_seller_name", "seller_name"),
        Index("idx_invoices_currency", "currency"),
        Index("idx_invoices_math_reconciled", "math_reconciled"),
        Index("idx_invoices_total_amount", "total_amount"),
    )

    doc_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.doc_id", ondelete="CASCADE"),
        primary_key=True,
    )
    invoice_number: Mapped[str | None] = mapped_column(String(128), nullable=True)
    seller_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    seller_address: Mapped[str | None] = mapped_column(Text, nullable=True)
    seller_phone: Mapped[str | None] = mapped_column(String(64), nullable=True)
    seller_email: Mapped[str | None] = mapped_column(String(256), nullable=True)
    buyer_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    buyer_address: Mapped[str | None] = mapped_column(Text, nullable=True)
    invoice_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    due_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    receipt_time: Mapped[str | None] = mapped_column(String(32), nullable=True)
    subtotal: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    tax_amount: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    tip_amount: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    discount_amount: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    total_amount: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    estimated_total: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    line_items_sum: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    reconciliation_diff: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    math_reconciled: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    currency: Mapped[str | None] = mapped_column(String(10), nullable=True)
    payment_terms: Mapped[str | None] = mapped_column(Text, nullable=True)

    document: Mapped[Document] = relationship(back_populates="invoice")


class LineItem(Base):
    """Normalized product line item paired from PROD_ITEM/QUANTITY/PRICE spans."""

    __tablename__ = "line_items"
    __table_args__ = (Index("idx_line_items_doc_id", "doc_id"),)

    item_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    doc_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.doc_id", ondelete="CASCADE"),
        nullable=False,
    )
    description: Mapped[str] = mapped_column(Text, nullable=False)
    quantity: Mapped[Decimal | None] = mapped_column(Numeric(12, 3), nullable=True)
    unit_price: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)
    line_total: Mapped[Decimal | None] = mapped_column(Numeric(12, 2), nullable=True)

    document: Mapped[Document] = relationship(back_populates="line_items")


class ChatSession(Base):
    """Conversational analytics thread persisted across turns."""

    __tablename__ = "chat_sessions"

    session_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    title: Mapped[str | None] = mapped_column(String(256), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    messages: Mapped[list[ChatMessage]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ChatMessage(Base):
    """Individual user/assistant turn with routed intent, SQL, citations, and chart JSON."""

    __tablename__ = "chat_messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant', 'system')", name="ck_chat_messages_role"),
        CheckConstraint(
            "routed_intent IS NULL OR routed_intent IN ('analytical', 'semantic', 'hybrid')",
            name="ck_chat_messages_intent",
        ),
        Index("idx_chat_messages_session_id", "session_id"),
    )

    message_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    session_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("chat_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    routed_intent: Mapped[str | None] = mapped_column(String(16), nullable=True)
    generated_sql: Mapped[str | None] = mapped_column(Text, nullable=True)
    retrieved_doc_ids: Mapped[list[str]] = mapped_column(
        PORTABLE_JSON,
        nullable=False,
        default=list,
    )
    chart_spec: Mapped[dict[str, Any] | None] = mapped_column(PORTABLE_JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    session: Mapped[ChatSession] = relationship(back_populates="messages")


class ReceiptIngestionLog(Base):
    """Audit log tracking pending and resolved receipt alignment failures."""

    __tablename__ = "receipt_ingestion_log"
    __table_args__ = (
        CheckConstraint("status IN ('PENDING_FIX', 'RESOLVED')", name="ck_receipt_log_status"),
        Index("idx_receipt_attempts", "doc_id", "event_id"),
    )

    event_id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    doc_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    sample_id: Mapped[str] = mapped_column(Text, nullable=False)
    batch_id: Mapped[str] = mapped_column(Text, nullable=False)
    token_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    detail: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
