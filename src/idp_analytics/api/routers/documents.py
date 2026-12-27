"""Document listing, image serving, HITL review, upload, and token ingestion endpoints."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from idp_analytics.api.deps import (
    ContainerDep,
    ResourceNotFoundError,
    parse_uuid_or_raise,
)
from idp_analytics.ingestion.service import UnsupportedFileTypeError
from idp_analytics.schemas import (
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentReviewRequest,
    DocumentUploadResponse,
    TokenIngestRequest,
)

router = APIRouter(prefix="/api/documents", tags=["documents"])
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@router.get("", response_model=DocumentListResponse)
def list_documents(
    container: ContainerDep,
    needs_review: bool | None = Query(default=None),
    split: str | None = Query(default=None),
    source: str | None = Query(default=None),
    seller_name: str | None = Query(default=None),
    anomaly_flag: str | None = Query(default=None),
    currency: str | None = Query(default=None),
    verification_status: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> DocumentListResponse:
    """List ingested/seeded documents with optional review, merchant, flag, and text filters."""
    return container.doc_repo.list_documents(
        needs_review=needs_review,
        split=split,
        source=source,
        seller_name=seller_name,
        anomaly_flag=anomaly_flag,
        currency=currency,
        verification_status=verification_status,
        search=search,
        limit=limit,
        offset=offset,
    )


@router.get("/{doc_id}", response_model=DocumentDetailResponse)
def get_document_detail(
    doc_id: str,
    container: ContainerDep,
) -> DocumentDetailResponse:
    """Fetch complete document, invoice, anomaly audit trail, and line-item detail."""
    canonical_id = parse_uuid_or_raise(doc_id, "doc_id")
    detail = container.doc_repo.get_document_detail(canonical_id)
    if detail is None:
        raise ResourceNotFoundError(f"Document '{canonical_id}' not found.")
    return detail


@router.get("/{doc_id}/image")
def get_document_image(
    doc_id: str,
    container: ContainerDep,
) -> FileResponse:
    """Serve receipt image inside project `data/` after strict traversal verification."""
    canonical_id = parse_uuid_or_raise(doc_id, "doc_id")
    detail = container.doc_repo.get_document_detail(canonical_id)
    if detail is None:
        raise ResourceNotFoundError(f"Document '{canonical_id}' not found.")
    img_path = container.doc_repo.get_document_image_path(canonical_id)
    if img_path is None:
        raise ResourceNotFoundError(f"No local image available for document '{canonical_id}'.")
    return FileResponse(path=img_path)


@router.patch("/{doc_id}/review", response_model=DocumentDetailResponse)
def review_document(
    doc_id: str,
    patch: DocumentReviewRequest,
    container: ContainerDep,
) -> DocumentDetailResponse:
    """Apply human-in-the-loop edits, recompute reconciliation math, and sync ChromaDB."""
    canonical_id = parse_uuid_or_raise(doc_id, "doc_id")
    updated = container.doc_repo.apply_review_correction(
        canonical_id,
        patch,
        vector_store=container.vector_store,
    )
    if updated is None:
        raise ResourceNotFoundError(f"Document '{canonical_id}' not found.")
    return updated


@router.delete("/{doc_id}")
def delete_document(
    doc_id: str,
    container: ContainerDep,
) -> dict[str, Any]:
    """Delete a document from PostgreSQL, ChromaDB, and `data/uploads/` when uploaded."""
    canonical_id = parse_uuid_or_raise(doc_id, "doc_id")
    deleted = container.doc_repo.delete_document(
        canonical_id,
        vector_store=container.vector_store,
    )
    if not deleted:
        raise ResourceNotFoundError(f"Document '{canonical_id}' not found.")
    return {"deleted": True, "doc_id": canonical_id}


@router.post("/upload", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(
    file: Annotated[UploadFile, File(...)],
    container: ContainerDep,
    model_name: Annotated[str, Form()] = "bilstm_crf",
    doc_type: Annotated[Literal["invoice", "receipt", "report"], Form()] = "receipt",
) -> DocumentUploadResponse:
    """Upload a receipt image or PDF, run OCR/PDF extraction + NER + normalization, and index."""
    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the 10 MB limit.")
    try:
        detail = container.ingestion_service.ingest_file(
            raw_bytes,
            file.filename or "upload.bin",
            model_name=model_name,
            doc_type=doc_type,
        )
    except UnsupportedFileTypeError:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return DocumentUploadResponse(
        document=detail,
        model_used=detail.extraction_model or model_name,
    )


@router.post("/ingest-tokens", response_model=DocumentUploadResponse, status_code=201)
def ingest_tokens(
    payload: TokenIngestRequest,
    container: ContainerDep,
) -> DocumentUploadResponse:
    """Ingest pre-tokenized words + boxes through NER, normalization, PostgreSQL, and Chroma."""
    try:
        detail = container.ingestion_service.ingest_tokens(
            payload.tokens,
            payload.bboxes,
            filename=payload.filename,
            model_name=payload.model_name,
            doc_type=payload.doc_type,
            ocr_confidences=payload.ocr_confidences,
            split=payload.split,
            sample_id=payload.sample_id,
        )
    except UnsupportedFileTypeError:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return DocumentUploadResponse(
        document=detail,
        model_used=detail.extraction_model or payload.model_name,
    )
