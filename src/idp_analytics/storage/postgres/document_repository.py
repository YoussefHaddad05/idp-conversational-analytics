"""PostgreSQL / SQLite document listing, review corrections, and summary repository."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import Engine, cast, delete, func, or_, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, selectinload

from idp_analytics.config import resolve_path
from idp_analytics.schemas import (
    AnalyticsSummaryResponse,
    DocumentDetailResponse,
    DocumentListItem,
    DocumentListResponse,
    DocumentReviewRequest,
    ExtractedLineItem,
    LineItemOut,
)
from idp_analytics.storage.normalizer import NormalizedReceipt
from idp_analytics.storage.postgres.database import get_session
from idp_analytics.storage.postgres.models import Document, Invoice, LineItem, ReceiptIngestionLog
from idp_analytics.storage.postgres.repository import (
    get_anomaly_breakdown,
    get_db_summary,
    get_reconciliation_stats,
    get_top_stores,
)

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


def _parse_uuid(doc_id: str | UUID) -> UUID | None:
    if isinstance(doc_id, UUID):
        return doc_id
    try:
        return UUID(str(doc_id).strip())
    except (ValueError, TypeError):
        return None


def _to_float(val: Decimal | float | int | None) -> float | None:
    return float(val) if val is not None else None


def _resolve_safe_image_path(filename: str | None) -> Path | None:
    """Resolve stored receipt filename strictly inside project `data/`, blocking traversal."""
    if not filename or not str(filename).strip():
        return None
    raw = str(filename).strip().replace("\\", "/")
    if raw.startswith("/") or ".." in Path(raw).parts:
        return None

    data_root = resolve_path("data").resolve()
    candidates = [
        resolve_path(raw),
        resolve_path("data/raw/wildreceipt") / raw,
        resolve_path("data/uploads") / Path(raw).name,
    ]
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_relative_to(data_root) and resolved.is_file():
            return resolved
    return None


def _to_detail_response(doc: Document) -> DocumentDetailResponse:
    inv = doc.invoice
    items = [
        LineItemOut(
            item_id=str(it.item_id),
            description=it.description,
            quantity=_to_float(it.quantity),
            unit_price=_to_float(it.unit_price),
            line_total=_to_float(it.line_total),
        )
        for it in doc.line_items
    ]
    return DocumentDetailResponse(
        doc_id=str(doc.doc_id),
        sample_id=doc.sample_id,
        filename=doc.filename,
        doc_type=doc.doc_type,
        source=doc.source,
        split=doc.split,
        upload_timestamp=doc.upload_timestamp,
        raw_text=doc.raw_text or "",
        summary=doc.summary,
        extraction_model=doc.extraction_model,
        source_model=doc.source_model,
        avg_confidence=doc.avg_confidence,
        needs_review=bool(doc.needs_review),
        status=doc.status,
        verification_status=doc.verification_status,
        ocr_recheck=doc.ocr_recheck,
        anomaly_flags=[str(f) for f in (doc.anomaly_flags or [])],
        corrections=[str(c) for c in (doc.corrections or [])],
        field_confidences={str(k): float(v) for k, v in (doc.field_confidences or {}).items()},
        invoice_number=inv.invoice_number if inv else None,
        seller_name=inv.seller_name if inv else None,
        seller_address=inv.seller_address if inv else None,
        seller_phone=inv.seller_phone if inv else None,
        seller_email=inv.seller_email if inv else None,
        buyer_name=inv.buyer_name if inv else None,
        buyer_address=inv.buyer_address if inv else None,
        invoice_date=inv.invoice_date if inv else None,
        due_date=inv.due_date if inv else None,
        receipt_time=inv.receipt_time if inv else None,
        subtotal=_to_float(inv.subtotal) if inv else None,
        tax_amount=_to_float(inv.tax_amount) if inv else None,
        tip_amount=_to_float(inv.tip_amount) if inv else None,
        discount_amount=_to_float(inv.discount_amount) if inv else None,
        total_amount=_to_float(inv.total_amount) if inv else None,
        estimated_total=_to_float(inv.estimated_total) if inv else None,
        line_items_sum=_to_float(inv.line_items_sum) if inv else None,
        reconciliation_diff=_to_float(inv.reconciliation_diff) if inv else None,
        math_reconciled=inv.math_reconciled if inv else None,
        currency=inv.currency if inv else None,
        payment_terms=inv.payment_terms if inv else None,
        line_items=items,
        has_image=_resolve_safe_image_path(doc.filename) is not None,
    )


def _unlink_if_uploaded_file(filename: str | None) -> None:
    """Remove local upload artifact only when strictly inside project `data/uploads/`."""
    if not filename or not str(filename).strip():
        return
    raw = str(filename).strip().replace("\\", "/")
    if raw.startswith("/") or ".." in Path(raw).parts:
        return
    uploads_root = resolve_path("data/uploads").resolve()
    candidates = [resolve_path(raw), uploads_root / Path(raw).name]
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_relative_to(uploads_root) and resolved.is_file():
            resolved.unlink(missing_ok=True)
            return


def _to_normalized_receipt(doc: Document) -> NormalizedReceipt:
    inv = doc.invoice
    doc_type = doc.doc_type if doc.doc_type in ("invoice", "receipt", "report") else "receipt"
    source = doc.source if doc.source in ("wildreceipt", "upload") else "upload"
    status = (
        doc.status if doc.status in ("processed", "needs_review", "verified", "failed") else "processed"
    )
    verification = (
        doc.verification_status
        if doc.verification_status in ("VERIFIED", "UNVERIFIED")
        else "UNVERIFIED"
    )
    recheck = (
        doc.ocr_recheck
        if doc.ocr_recheck in ("NOT_REQUIRED", "UNAVAILABLE", "FAILED", "COMPLETED")
        else "NOT_REQUIRED"
    )
    return NormalizedReceipt(
        doc_id=str(doc.doc_id),
        sample_id=doc.sample_id or str(doc.doc_id),
        filename=doc.filename,
        doc_type=doc_type,  # type: ignore[arg-type]
        source=source,  # type: ignore[arg-type]
        upload_timestamp=doc.upload_timestamp,
        invoice_number=inv.invoice_number if inv else None,
        seller_name=inv.seller_name if inv else None,
        seller_address=inv.seller_address if inv else None,
        seller_phone=inv.seller_phone if inv else None,
        seller_email=inv.seller_email if inv else None,
        buyer_name=inv.buyer_name if inv else None,
        buyer_address=inv.buyer_address if inv else None,
        invoice_date=inv.invoice_date if inv else None,
        due_date=inv.due_date if inv else None,
        receipt_time=inv.receipt_time if inv else None,
        subtotal=inv.subtotal if inv else None,
        tax_amount=inv.tax_amount if inv else None,
        tip_amount=inv.tip_amount if inv else None,
        discount_amount=inv.discount_amount if inv else None,
        total_amount=inv.total_amount if inv else None,
        estimated_total=inv.estimated_total if inv else None,
        line_items_sum=inv.line_items_sum if inv else None,
        reconciliation_diff=inv.reconciliation_diff if inv else None,
        math_reconciled=inv.math_reconciled if inv else None,
        currency=inv.currency if inv else None,
        payment_terms=inv.payment_terms if inv else None,
        line_items=[
            ExtractedLineItem(
                description=it.description,
                quantity=it.quantity,
                unit_price=it.unit_price,
                line_total=it.line_total,
            )
            for it in doc.line_items
        ],
        raw_text=doc.raw_text or "",
        summary=doc.summary,
        extraction_model=doc.extraction_model or "bilstm_crf",
        field_confidences={str(k): float(v) for k, v in (doc.field_confidences or {}).items()},
        avg_confidence=float(doc.avg_confidence or 0.0),
        needs_review=bool(doc.needs_review),
        status=status,  # type: ignore[arg-type]
        verification_status=verification,  # type: ignore[arg-type]
        anomaly_flags=[str(f) for f in (doc.anomaly_flags or [])],
        corrections=[str(c) for c in (doc.corrections or [])],
        ocr_recheck=recheck,  # type: ignore[arg-type]
    )


def _recompute_math_fields(inv: Invoice, items: list[LineItem], flags: list[str]) -> list[str]:
    """Recompute line_items_sum, reconciliation_diff, math_reconciled, and math flags."""
    item_totals = [it.line_total for it in items]
    line_sum = (
        sum(item_totals, ZERO)
        if item_totals and all(val is not None for val in item_totals)
        else None
    )
    inv.line_items_sum = line_sum

    base = inv.subtotal if inv.subtotal is not None else line_sum
    if inv.total_amount is not None and base is not None:
        diff = (
            inv.total_amount
            - base
            - (inv.tax_amount or ZERO)
            - (inv.tip_amount or ZERO)
            + (inv.discount_amount or ZERO)
        )
    else:
        diff = None
    inv.reconciliation_diff = diff

    cleaned_flags = [
        f for f in flags if f not in {"LINE_SUM_MISMATCH", "MATH_MISMATCH", "SUBTOTAL_GT_TOTAL"}
    ]
    if inv.subtotal is not None and line_sum is not None and abs(line_sum - inv.subtotal) > CENT:
        cleaned_flags.append("LINE_SUM_MISMATCH")
    if diff is not None and abs(diff) > CENT:
        cleaned_flags.append("MATH_MISMATCH")
    if inv.subtotal is not None and inv.total_amount is not None:
        if inv.subtotal < ZERO and inv.total_amount < ZERO:
            if abs(inv.subtotal) > abs(inv.total_amount) + CENT:
                cleaned_flags.append("SUBTOTAL_GT_TOTAL")
        elif inv.subtotal > inv.total_amount + CENT:
            cleaned_flags.append("SUBTOTAL_GT_TOTAL")

    reconciled = None if diff is None else abs(diff) <= CENT
    if set(cleaned_flags) & {"LINE_SUM_MISMATCH", "LINE_PRICE_MISMATCH", "SUBTOTAL_GT_TOTAL"}:
        reconciled = False
    inv.math_reconciled = reconciled

    if inv.total_amount is not None:
        cleaned_flags = [f for f in cleaned_flags if f != "MISSING_TOTAL"]
    if inv.invoice_date is not None:
        cleaned_flags = [f for f in cleaned_flags if f != "MISSING_DATE"]

    return sorted(set(cleaned_flags))


class DocumentRepository:
    """Read/write repository for Phase 6 document browsing, review edits, and summaries."""

    def __init__(self, engine: Engine | None = None, ro_engine: Engine | None = None) -> None:
        self._engine = engine
        self._ro_engine = ro_engine or engine

    def list_documents(
        self,
        *,
        needs_review: bool | None = None,
        split: str | None = None,
        source: str | None = None,
        seller_name: str | None = None,
        anomaly_flag: str | None = None,
        currency: str | None = None,
        verification_status: str | None = None,
        search: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> DocumentListResponse:
        """Return paginated documents filtered by review status, merchant, flags, or search text."""
        eff_limit = max(1, min(limit, 200))
        eff_offset = max(0, offset)

        with get_session(self._ro_engine) as session:
            dialect = session.bind.dialect.name if session.bind is not None else ""
            stmt = (
                select(Document, Invoice)
                .outerjoin(Invoice, Invoice.doc_id == Document.doc_id)
                .order_by(Document.upload_timestamp.desc(), Document.sample_id.asc())
            )
            if needs_review is not None:
                stmt = stmt.where(Document.needs_review.is_(needs_review))
            if source and source.strip():
                stmt = stmt.where(Document.source == source.strip().lower())
            if split and split.strip():
                clean_split = split.strip()
                if clean_split.lower() == "upload":
                    stmt = stmt.where(Document.source == "upload")
                else:
                    stmt = stmt.where(Document.split == clean_split)
            if seller_name:
                stmt = stmt.where(Invoice.seller_name.ilike(f"%{seller_name.strip()}%"))
            if currency:
                stmt = stmt.where(Invoice.currency == currency.strip().upper())
            if verification_status:
                stmt = stmt.where(Document.verification_status == verification_status.strip().upper())
            if search and search.strip():
                pattern = f"%{search.strip()}%"
                stmt = stmt.where(
                    or_(
                        Invoice.seller_name.ilike(pattern),
                        Document.sample_id.ilike(pattern),
                        Document.filename.ilike(pattern),
                        Document.raw_text.ilike(pattern),
                    )
                )
            if anomaly_flag and anomaly_flag.strip() and dialect == "postgresql":
                stmt = stmt.where(
                    cast(Document.anomaly_flags, JSONB).contains([anomaly_flag.strip()])
                )

            if anomaly_flag and anomaly_flag.strip() and dialect != "postgresql":
                target_flag = anomaly_flag.strip()
                all_rows = [
                    (doc, inv)
                    for doc, inv in session.execute(stmt).all()
                    if target_flag in (doc.anomaly_flags or [])
                ]
                total = len(all_rows)
                page_rows = all_rows[eff_offset : eff_offset + eff_limit]
            else:
                count_stmt = select(func.count()).select_from(stmt.subquery())
                total = int(session.scalar(count_stmt) or 0)
                page_rows = session.execute(stmt.offset(eff_offset).limit(eff_limit)).all()

            items = [
                DocumentListItem(
                    doc_id=str(doc.doc_id),
                    sample_id=doc.sample_id,
                    filename=doc.filename,
                    doc_type=doc.doc_type,
                    source=doc.source,
                    split=doc.split,
                    upload_timestamp=doc.upload_timestamp,
                    extraction_model=doc.extraction_model,
                    source_model=doc.source_model,
                    avg_confidence=doc.avg_confidence,
                    needs_review=bool(doc.needs_review),
                    status=doc.status,
                    verification_status=doc.verification_status,
                    anomaly_flags=[str(f) for f in (doc.anomaly_flags or [])],
                    seller_name=inv.seller_name if inv else None,
                    invoice_date=inv.invoice_date if inv else None,
                    total_amount=_to_float(inv.total_amount) if inv else None,
                    currency=inv.currency if inv else None,
                    math_reconciled=inv.math_reconciled if inv else None,
                )
                for doc, inv in page_rows
            ]
            return DocumentListResponse(
                items=items,
                total=total,
                limit=eff_limit,
                offset=eff_offset,
            )

    def _load_doc_orm(self, session: Session, doc_uuid: UUID) -> Document | None:
        stmt = (
            select(Document)
            .where(Document.doc_id == doc_uuid)
            .options(selectinload(Document.invoice), selectinload(Document.line_items))
        )
        return session.scalars(stmt).first()

    def get_document_detail(self, doc_id: str) -> DocumentDetailResponse | None:
        """Fetch full document, invoice, and line items by UUID string."""
        doc_uuid = _parse_uuid(doc_id)
        if doc_uuid is None:
            return None
        with get_session(self._ro_engine) as session:
            doc = self._load_doc_orm(session, doc_uuid)
            if doc is None:
                return None
            return _to_detail_response(doc)

    def get_document_image_path(self, doc_id: str) -> Path | None:
        """Resolve local receipt image path inside `data/` with traversal protection."""
        doc_uuid = _parse_uuid(doc_id)
        if doc_uuid is None:
            return None
        with get_session(self._ro_engine) as session:
            filename = session.scalar(select(Document.filename).where(Document.doc_id == doc_uuid))
            return _resolve_safe_image_path(filename)

    def apply_review_correction(
        self,
        doc_id: str,
        patch: DocumentReviewRequest,
        *,
        vector_store: Any | None = None,
    ) -> DocumentDetailResponse | None:
        """Apply human-in-the-loop corrections in one transaction and re-index ChromaDB."""
        doc_uuid = _parse_uuid(doc_id)
        if doc_uuid is None:
            return None

        receipt_for_chroma: NormalizedReceipt | None = None
        result: DocumentDetailResponse | None = None

        with get_session(self._engine) as session:
            doc = self._load_doc_orm(session, doc_uuid)
            if doc is None:
                return None

            inv = doc.invoice
            if inv is None:
                inv = Invoice(doc_id=doc.doc_id)
                session.add(inv)
                doc.invoice = inv

            invoice_fields = (
                "invoice_number",
                "seller_name",
                "seller_address",
                "seller_phone",
                "seller_email",
                "buyer_name",
                "buyer_address",
                "invoice_date",
                "due_date",
                "receipt_time",
                "subtotal",
                "tax_amount",
                "tip_amount",
                "discount_amount",
                "total_amount",
                "currency",
                "payment_terms",
            )
            edited_fields: list[str] = []
            for field in invoice_fields:
                if field in patch.model_fields_set:
                    setattr(inv, field, getattr(patch, field))
                    edited_fields.append(field)

            if "line_items" in patch.model_fields_set and patch.line_items is not None:
                session.execute(delete(LineItem).where(LineItem.doc_id == doc_uuid))
                new_items: list[LineItem] = []
                for entry in patch.line_items:
                    li = LineItem(
                        doc_id=doc_uuid,
                        description=entry.description,
                        quantity=entry.quantity,
                        unit_price=entry.unit_price,
                        line_total=entry.line_total,
                    )
                    session.add(li)
                    new_items.append(li)
                session.flush()
                doc.line_items = new_items
                edited_fields.append("line_items")

            doc.anomaly_flags = _recompute_math_fields(
                inv,
                list(doc.line_items),
                [str(f) for f in (doc.anomaly_flags or [])],
            )

            eff_verification = patch.verification_status or "VERIFIED"
            doc.verification_status = eff_verification
            if patch.needs_review is not None:
                doc.needs_review = patch.needs_review
            else:
                doc.needs_review = eff_verification != "VERIFIED"

            if patch.status is not None:
                doc.status = patch.status
            elif doc.verification_status == "VERIFIED" and not doc.needs_review:
                doc.status = "verified"
            else:
                doc.status = "needs_review" if doc.needs_review else "processed"

            note = (
                patch.correction_note.strip()
                if patch.correction_note and patch.correction_note.strip()
                else f"Manual review applied ({', '.join(edited_fields) or 'status'})"
            )
            doc.corrections = [*(doc.corrections or []), note]

            session.flush()
            session.refresh(doc)
            session.refresh(inv)
            result = _to_detail_response(doc)
            if vector_store is not None:
                receipt_for_chroma = _to_normalized_receipt(doc)

        if vector_store is not None and receipt_for_chroma is not None:
            vector_store.index_document(receipt_for_chroma)

        return result

    def delete_document(
        self,
        doc_id: str,
        *,
        vector_store: Any | None = None,
    ) -> bool:
        """Delete a document from PostgreSQL, ChromaDB, and local `data/uploads/`."""
        doc_uuid = _parse_uuid(doc_id)
        if doc_uuid is None:
            return False

        filename_to_clean: str | None = None
        with get_session(self._engine) as session:
            doc = session.get(Document, doc_uuid)
            if doc is None:
                return False
            filename_to_clean = doc.filename
            session.execute(
                delete(ReceiptIngestionLog).where(ReceiptIngestionLog.doc_id == doc_uuid)
            )
            session.delete(doc)
            session.flush()

        if vector_store is not None:
            vector_store.delete_document(str(doc_uuid))

        _unlink_if_uploaded_file(filename_to_clean)
        return True

    def get_analytics_summary(self) -> AnalyticsSummaryResponse:
        """Return DB counts, reconciliation breakdown, top stores, anomalies, and currencies."""
        # Uses primary engine because get_db_summary also inspects chat/ingestion_log tables.
        with get_session(self._engine) as session:
            currency_rows = session.execute(
                select(Invoice.currency, func.count(Invoice.doc_id))
                .where(Invoice.currency.is_not(None))
                .group_by(Invoice.currency)
                .order_by(func.count(Invoice.doc_id).desc(), Invoice.currency.asc())
            ).all()
            currencies = {str(curr): int(cnt) for curr, cnt in currency_rows}
            return AnalyticsSummaryResponse(
                db_summary=get_db_summary(session),
                reconciliation=get_reconciliation_stats(session),
                top_stores=get_top_stores(session, limit=10),
                anomaly_breakdown=get_anomaly_breakdown(session),
                currencies=currencies,
            )
