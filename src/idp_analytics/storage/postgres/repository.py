"""Idempotent PostgreSQL repository and analytics helpers for NormalizedReceipt."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from idp_analytics.storage.normalizer import NormalizedReceipt
from idp_analytics.storage.postgres.models import (
    ChatMessage,
    ChatSession,
    Document,
    Invoice,
    LineItem,
    ReceiptIngestionLog,
)


def _to_uuid(doc_id: str | UUID) -> UUID:
    return doc_id if isinstance(doc_id, UUID) else UUID(str(doc_id))


def upsert_receipt(
    session: Session,
    receipt: NormalizedReceipt,
    *,
    split: str | None = None,
    source_model: str | None = None,
) -> Document:
    """Idempotently upsert one NormalizedReceipt into documents, invoices, and line_items."""
    doc_uuid = _to_uuid(receipt.doc_id)
    eff_source_model = source_model or receipt.extraction_model

    doc = session.get(Document, doc_uuid)
    serialized_spans = [s.model_dump(mode="json") for s in receipt.original_spans]
    serialized_candidates = [c.model_dump(mode="json") for c in receipt.candidates]

    if doc is None:
        doc = Document(
            doc_id=doc_uuid,
            sample_id=receipt.sample_id,
            filename=receipt.filename,
            doc_type=receipt.doc_type,
            source=receipt.source,
            split=split,
            upload_timestamp=receipt.upload_timestamp,
            raw_text=receipt.raw_text,
            summary=receipt.summary,
            extraction_model=receipt.extraction_model,
            source_model=eff_source_model,
            avg_confidence=float(receipt.avg_confidence),
            needs_review=bool(receipt.needs_review),
            status=receipt.status,
            verification_status=receipt.verification_status,
            ocr_recheck=receipt.ocr_recheck,
            anomaly_flags=list(receipt.anomaly_flags),
            corrections=list(receipt.corrections),
            field_confidences={str(k): float(v) for k, v in receipt.field_confidences.items()},
            original_spans=serialized_spans,
            candidates=serialized_candidates,
        )
        session.add(doc)
    else:
        doc.sample_id = receipt.sample_id
        doc.filename = receipt.filename
        doc.doc_type = receipt.doc_type
        doc.source = receipt.source
        if split is not None:
            doc.split = split
        doc.upload_timestamp = receipt.upload_timestamp
        doc.raw_text = receipt.raw_text
        doc.summary = receipt.summary
        doc.extraction_model = receipt.extraction_model
        doc.source_model = eff_source_model
        doc.avg_confidence = float(receipt.avg_confidence)
        doc.needs_review = bool(receipt.needs_review)
        doc.status = receipt.status
        doc.verification_status = receipt.verification_status
        doc.ocr_recheck = receipt.ocr_recheck
        doc.anomaly_flags = list(receipt.anomaly_flags)
        doc.corrections = list(receipt.corrections)
        doc.field_confidences = {str(k): float(v) for k, v in receipt.field_confidences.items()}
        doc.original_spans = serialized_spans
        doc.candidates = serialized_candidates

    invoice = session.get(Invoice, doc_uuid)
    if invoice is None:
        invoice = Invoice(doc_id=doc_uuid)
        session.add(invoice)

    invoice.invoice_number = receipt.invoice_number
    invoice.seller_name = receipt.seller_name
    invoice.seller_address = receipt.seller_address
    invoice.seller_phone = receipt.seller_phone
    invoice.seller_email = receipt.seller_email
    invoice.buyer_name = receipt.buyer_name
    invoice.buyer_address = receipt.buyer_address
    invoice.invoice_date = receipt.invoice_date
    invoice.due_date = receipt.due_date
    invoice.receipt_time = receipt.receipt_time
    invoice.subtotal = receipt.subtotal
    invoice.tax_amount = receipt.tax_amount
    invoice.tip_amount = receipt.tip_amount
    invoice.discount_amount = receipt.discount_amount
    invoice.total_amount = receipt.total_amount
    invoice.estimated_total = receipt.estimated_total
    invoice.line_items_sum = receipt.line_items_sum
    invoice.reconciliation_diff = receipt.reconciliation_diff
    invoice.math_reconciled = receipt.math_reconciled
    invoice.currency = receipt.currency
    invoice.payment_terms = receipt.payment_terms

    # Flush parent document/invoice before replacing line items cleanly
    session.flush()
    session.execute(delete(LineItem).where(LineItem.doc_id == doc_uuid))
    for item in receipt.line_items:
        session.add(
            LineItem(
                doc_id=doc_uuid,
                description=item.description,
                quantity=item.quantity,
                unit_price=item.unit_price,
                line_total=item.line_total,
            )
        )
    session.flush()
    return doc


def upsert_batch(
    session: Session,
    items: Iterable[NormalizedReceipt | tuple[NormalizedReceipt, str | None]],
    *,
    split: str | None = None,
    source_model: str | None = None,
) -> int:
    """Idempotently upsert a sequence of receipts (or `(receipt, split)` pairs)."""
    count = 0
    for entry in items:
        if isinstance(entry, tuple):
            receipt, item_split = entry
        else:
            receipt, item_split = entry, split
        upsert_receipt(session, receipt, split=item_split, source_model=source_model)
        count += 1
    return count


def log_ingestion_event(
    session: Session,
    *,
    doc_id: str | UUID,
    sample_id: str,
    batch_id: str,
    token_digest: str,
    status: str,
    detail: str,
) -> ReceiptIngestionLog:
    """Record a receipt_ingestion_log row via SQLAlchemy ORM (useful for SQLite/unit tests)."""
    row = ReceiptIngestionLog(
        doc_id=_to_uuid(doc_id),
        sample_id=sample_id,
        batch_id=batch_id,
        token_digest=token_digest,
        status=status,
        detail=detail,
    )
    session.add(row)
    session.flush()
    return row


def get_db_summary(session: Session) -> dict[str, Any]:
    """Return high-level row counts across core tables and split breakdown."""
    doc_count = int(session.scalar(select(func.count()).select_from(Document)) or 0)
    inv_count = int(session.scalar(select(func.count()).select_from(Invoice)) or 0)
    item_count = int(session.scalar(select(func.count()).select_from(LineItem)) or 0)
    chat_sess_count = int(session.scalar(select(func.count()).select_from(ChatSession)) or 0)
    chat_msg_count = int(session.scalar(select(func.count()).select_from(ChatMessage)) or 0)
    log_count = int(session.scalar(select(func.count()).select_from(ReceiptIngestionLog)) or 0)

    split_rows = session.execute(
        select(Document.split, func.count()).group_by(Document.split)
    ).all()
    splits = {str(s or "unspecified"): int(c) for s, c in split_rows}
    return {
        "documents": doc_count,
        "invoices": inv_count,
        "line_items": item_count,
        "chat_sessions": chat_sess_count,
        "chat_messages": chat_msg_count,
        "receipt_ingestion_log": log_count,
        "splits": splits,
    }


def get_doc_ids(
    session: Session,
    *,
    split: str | None = None,
    verified_only: bool = False,
) -> list[str]:
    """Return ordered UUID strings for stored documents matching optional filters."""
    stmt = select(Document.doc_id)
    if split is not None:
        stmt = stmt.where(Document.split == split)
    if verified_only:
        stmt = stmt.where(Document.verification_status == "VERIFIED")
    stmt = stmt.order_by(Document.sample_id.asc(), Document.doc_id.asc())
    return [str(uid) for uid in session.scalars(stmt).all()]


def get_top_stores(session: Session, *, limit: int = 10) -> list[dict[str, Any]]:
    """Return top merchants ranked by receipt count and total extracted spend."""
    rows = session.execute(
        select(
            Invoice.seller_name,
            func.count(Invoice.doc_id).label("receipt_count"),
            func.coalesce(func.sum(Invoice.total_amount), 0).label("total_spend"),
            func.avg(Invoice.total_amount).label("avg_total"),
        )
        .where(Invoice.seller_name.is_not(None))
        .group_by(Invoice.seller_name)
        .order_by(func.count(Invoice.doc_id).desc(), func.coalesce(func.sum(Invoice.total_amount), 0).desc())
        .limit(limit)
    ).all()
    return [
        {
            "seller_name": str(name),
            "receipt_count": int(cnt),
            "total_spend": float(total) if total is not None else 0.0,
            "avg_total": round(float(avg), 2) if avg is not None else None,
        }
        for name, cnt, total, avg in rows
    ]


def get_reconciliation_stats(session: Session) -> dict[str, Any]:
    """Summarize arithmetic reconciliation, verification, and review statuses."""
    total_docs = int(session.scalar(select(func.count()).select_from(Document)) or 0)
    reconciled = int(
        session.scalar(
            select(func.count()).select_from(Invoice).where(Invoice.math_reconciled.is_(True))
        )
        or 0
    )
    mismatched = int(
        session.scalar(
            select(func.count()).select_from(Invoice).where(Invoice.math_reconciled.is_(False))
        )
        or 0
    )
    uncheckable = int(
        session.scalar(
            select(func.count()).select_from(Invoice).where(Invoice.math_reconciled.is_(None))
        )
        or 0
    )
    needs_review = int(
        session.scalar(
            select(func.count()).select_from(Document).where(Document.needs_review.is_(True))
        )
        or 0
    )
    verified = int(
        session.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.verification_status == "VERIFIED")
        )
        or 0
    )
    with_items = int(
        session.scalar(select(func.count(func.distinct(LineItem.doc_id)))) or 0
    )
    avg_abs_diff = session.scalar(
        select(func.avg(func.abs(Invoice.reconciliation_diff))).where(
            Invoice.reconciliation_diff.is_not(None)
        )
    )
    return {
        "total_docs": total_docs,
        "reconciled": reconciled,
        "mismatched": mismatched,
        "uncheckable": uncheckable,
        "needs_review": needs_review,
        "verified": verified,
        "unverified": max(0, total_docs - verified),
        "with_line_items": with_items,
        "avg_abs_reconciliation_diff": round(float(avg_abs_diff), 4)
        if avg_abs_diff is not None
        else None,
    }


def get_anomaly_breakdown(session: Session) -> dict[str, int]:
    """Count occurrences of every anomaly flag across persisted documents."""
    counts: Counter[str] = Counter()
    for flags in session.scalars(select(Document.anomaly_flags)).all():
        if isinstance(flags, Sequence) and not isinstance(flags, (str, bytes)):
            for flag in flags:
                counts[str(flag)] += 1
    return dict(counts.most_common())
