"""Document chunking and metadata helpers for ChromaDB indexing."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from idp_analytics.schemas import ExtractedInvoice
from idp_analytics.storage.normalizer import (
    NormalizedReceipt,
    to_chroma_document,
    to_chroma_metadata,
)

MetadataValue = str | int | float | bool
SINGLE_CHUNK_TYPES = frozenset({"receipt", "invoice"})
DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 100


class DocumentChunk(BaseModel):
    """One chunk ready for embedding and upsert into ChromaDB."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, MetadataValue]


def sanitize_chroma_metadata(raw: dict[str, Any]) -> dict[str, MetadataValue]:
    """Convert mapping values into ChromaDB-supported scalar types, omitting nulls."""
    cleaned: dict[str, MetadataValue] = {}
    for key, value in raw.items():
        if value is None:
            continue
        if isinstance(value, (bool, int, float, str)):
            cleaned[key] = value
        elif isinstance(value, Decimal):
            cleaned[key] = float(value)
        elif isinstance(value, (datetime, date)):
            cleaned[key] = value.isoformat()
        elif isinstance(value, UUID):
            cleaned[key] = str(value)
        else:
            raise TypeError(
                f"Unsupported Chroma metadata value type for '{key}': {type(value).__name__}"
            )
    return cleaned


def build_receipt_metadata(
    record: NormalizedReceipt | ExtractedInvoice,
) -> dict[str, MetadataValue]:
    """Build synchronized PostgreSQL-linked metadata for a receipt or invoice record."""
    if isinstance(record, NormalizedReceipt):
        return sanitize_chroma_metadata(to_chroma_metadata(record))

    raw: dict[str, Any] = {
        "doc_id": str(record.doc_id),
        "doc_type": record.doc_type,
        "filename": record.filename,
        "source": record.source,
        "seller_name": record.seller_name,
        "invoice_date": record.invoice_date,
        "total_amount": record.total_amount,
        "subtotal": record.subtotal,
        "tax_amount": record.tax_amount,
        "tip_amount": record.tip_amount,
        "currency": record.currency,
        "needs_review": record.needs_review,
        "status": record.status,
    }
    return sanitize_chroma_metadata(raw)


def build_receipt_text(record: NormalizedReceipt | ExtractedInvoice) -> str:
    """Format a normalized receipt or extracted invoice into searchable text."""
    if isinstance(record, NormalizedReceipt):
        return to_chroma_document(record)

    meta = build_receipt_metadata(record)
    header = "\n".join(f"{k}: {v}" for k, v in meta.items())
    parts = [header]
    if record.summary:
        parts.append(f"Summary:\n{record.summary}")
    if record.raw_text:
        parts.append(f"Original document:\n{record.raw_text}")
    return "\n".join(part for part in parts if part)


def _split_words(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return chunks


def chunk_document(
    record: NormalizedReceipt | ExtractedInvoice,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    force_chunk: bool = False,
) -> list[DocumentChunk]:
    """Chunk a document using single-chunk receipts/invoices and overlapping report windows."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")

    doc_id = str(record.doc_id)
    metadata = build_receipt_metadata(record)
    metadata["doc_id"] = doc_id
    full_text = build_receipt_text(record).strip()
    if not full_text:
        raise ValueError(f"Document '{doc_id}' produced empty text and cannot be indexed")

    if not force_chunk and record.doc_type in SINGLE_CHUNK_TYPES:
        texts = [full_text]
    else:
        texts = _split_words(full_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    total = len(texts)
    return [
        DocumentChunk(
            chunk_id=f"{doc_id}:{idx}",
            doc_id=doc_id,
            text=text,
            metadata={
                **metadata,
                "chunk_index": idx,
                "chunk_count": total,
            },
        )
        for idx, text in enumerate(texts)
    ]
