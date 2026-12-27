"""End-to-end live document ingestion orchestrator (PDF/Image -> OCR -> NER -> Normalize -> DB + Chroma)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from PIL import Image
from sqlalchemy import Engine

from idp_analytics.config import PROJECT_ROOT, Settings, get_settings, resolve_path
from idp_analytics.ingestion.ner_runner import LocalNERRunner, list_available_models
from idp_analytics.ingestion.ocr_adapter import OCRAdapter
from idp_analytics.ingestion.pdf_extractor import extract_pdf
from idp_analytics.schemas import DocumentDetailResponse
from idp_analytics.storage.chroma.store import ChromaVectorStore
from idp_analytics.storage.normalizer import normalize_receipt
from idp_analytics.storage.postgres.database import get_session
from idp_analytics.storage.postgres.document_repository import DocumentRepository
from idp_analytics.storage.postgres.ingestion_log import token_digest
from idp_analytics.storage.postgres.repository import log_ingestion_event, upsert_receipt
from idp_analytics.storage.receipt_spans import CURRENCY_RE, parse_amount, same_row

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_UPLOAD_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | {".pdf"}


class UnsupportedFileTypeError(ValueError):
    """Raised when an uploaded document uses an unsupported extension."""


def _sanitize_upload_filename(filename: str) -> tuple[str, str]:
    clean_name = Path(filename or "upload.bin").name
    ext = Path(clean_name).suffix.lower()
    if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_UPLOAD_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{ext or '<none>'}'. Supported: {supported}."
        )
    return clean_name, ext


_NUMERIC_BRIDGE_RE = re.compile(r"^[+-]?\d+(?:[.,]\d+)*%?$")
_SUMMARY_BRIDGE_WORDS = frozenset(
    {"subtotal", "total", "tax", "cash", "change", "due", "balance"}
)
_MAX_PROD_BRIDGE_O_TOKENS = 2


def _is_non_item_bridge_token(token: str) -> bool:
    cleaned = token.strip()
    if not cleaned:
        return True
    if cleaned.lower().strip(":.,") in _SUMMARY_BRIDGE_WORDS:
        return True
    if parse_amount(cleaned) is not None or CURRENCY_RE.search(cleaned):
        return True
    return bool(_NUMERIC_BRIDGE_RE.fullmatch(cleaned))


def _merge_same_line_prod_items(
    tokens: Sequence[str],
    bio_tags: Sequence[str],
    bboxes: Sequence[Sequence[int]] | None,
) -> list[str]:
    """Merge fragmented same-row PROD_ITEM tags on live uploads without altering WildReceipt eval."""
    merged = list(bio_tags)
    if (
        bboxes is None
        or not tokens
        or len(tokens) != len(merged)
        or len(bboxes) != len(tokens)
    ):
        return merged

    prev_prod: int | None = None
    for i, tag in enumerate(merged):
        if tag == "I-PROD_ITEM":
            if prev_prod is not None:
                prev_prod = i
            continue
        if tag != "B-PROD_ITEM":
            continue

        if prev_prod is not None and i - prev_prod - 1 <= _MAX_PROD_BRIDGE_O_TOKENS:
            can_merge = same_row(bboxes[prev_prod], bboxes[i])
            if can_merge:
                for j in range(prev_prod + 1, i):
                    if (
                        merged[j] != "O"
                        or not same_row(bboxes[prev_prod], bboxes[j])
                        or _is_non_item_bridge_token(tokens[j])
                    ):
                        can_merge = False
                        break
            if can_merge:
                for k in range(prev_prod, i):
                    left_box, right_box = bboxes[k], bboxes[k + 1]
                    avg_height = 0.5 * (
                        (left_box[3] - left_box[1]) + (right_box[3] - right_box[1])
                    )
                    x_gap = right_box[0] - left_box[2]
                    if x_gap > max(3.0 * avg_height, 80.0) or x_gap < -max(0.5 * avg_height, 10.0):
                        can_merge = False
                        break
            if can_merge:
                for j in range(prev_prod + 1, i + 1):
                    merged[j] = "I-PROD_ITEM"
        prev_prod = i

    return merged


def _to_stored_filename(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


class DocumentIngestionService:
    """Orchestrate file extraction, NER inference, normalization, PostgreSQL, and ChromaDB indexing."""

    def __init__(
        self,
        *,
        rw_engine: Engine,
        vector_store: ChromaVectorStore | None = None,
        ocr_adapter: OCRAdapter | None = None,
        ner_runner: Any | None = None,
        upload_dir: str | Path = "data/uploads",
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.rw_engine = rw_engine
        self.vector_store = vector_store
        self.ocr_adapter = ocr_adapter or OCRAdapter(settings=self.settings)
        self.ner_runner = ner_runner or LocalNERRunner(
            default_model="bilstm_crf",
            device="cpu",
        )
        self.upload_dir = resolve_path(upload_dir)
        self.doc_repo = DocumentRepository(engine=rw_engine)

    def available_models(self) -> list[str]:
        return list_available_models()

    def ingest_tokens(
        self,
        tokens: Sequence[str],
        bboxes: Sequence[Sequence[int]] | None = None,
        *,
        filename: str,
        model_name: str = "bilstm_crf",
        image_path: str | Path | None = None,
        image: Image.Image | None = None,
        source_type: Literal["wildreceipt", "upload"] = "upload",
        doc_type: Literal["invoice", "receipt", "report"] = "receipt",
        ocr_confidences: Sequence[float] | None = None,
        split: str | None = None,
        sample_id: str | None = None,
    ) -> DocumentDetailResponse:
        """Run NER -> normalize_receipt -> PostgreSQL + ChromaDB indexing for extracted tokens."""
        clean_tokens = [str(tok) for tok in tokens if str(tok).strip()]
        if not clean_tokens:
            raise ValueError("Cannot ingest document with zero non-empty tokens.")

        eff_boxes: list[list[int]] | None = (
            [[int(c) for c in box[:4]] for box in bboxes] if bboxes is not None else None
        )
        if eff_boxes is not None and len(eff_boxes) != len(clean_tokens):
            raise ValueError(
                f"tokens ({len(clean_tokens)}) and bboxes ({len(eff_boxes)}) length mismatch."
            )

        eff_confs: list[float] | None = (
            [float(c) for c in ocr_confidences] if ocr_confidences is not None else None
        )
        if eff_confs is not None and len(eff_confs) != len(clean_tokens):
            eff_confs = None

        eff_sample_id = sample_id or f"upload_{uuid4().hex[:12]}"
        eff_model = (model_name or "bilstm_crf").strip().lower()
        bio_tags = self.ner_runner.predict_tags(
            eff_model,
            clean_tokens,
            eff_boxes,
            image_path=image_path,
            image=image,
        )
        if source_type == "upload" and eff_boxes:
            bio_tags = _merge_same_line_prod_items(clean_tokens, bio_tags, eff_boxes)

        resolved_image_path = Path(image_path) if image_path is not None else None
        receipt = normalize_receipt(
            eff_sample_id,
            clean_tokens,
            bio_tags,
            bboxes=eff_boxes,
            confidences=eff_confs,
            image_path=resolved_image_path,
            source=source_type,
            filename=filename,
            extraction_model=eff_model,
            confidence_threshold=self.settings.ner_confidence_threshold,
        )
        if doc_type != receipt.doc_type:
            receipt = receipt.model_copy(update={"doc_type": doc_type})

        batch_id = f"api-{uuid4().hex[:12]}"
        digest = token_digest(clean_tokens)
        with get_session(self.rw_engine) as session:
            upsert_receipt(session, receipt, split=split, source_model=eff_model)
            log_ingestion_event(
                session,
                doc_id=receipt.doc_id,
                sample_id=receipt.sample_id or eff_sample_id,
                batch_id=batch_id,
                token_digest=digest,
                status="RESOLVED",
                detail=f"Ingested via FastAPI ({eff_model})",
            )

        if self.vector_store is not None:
            self.vector_store.index_documents([receipt])

        detail = self.doc_repo.get_document_detail(str(receipt.doc_id))
        if detail is None:  # pragma: no cover - defensive invariant
            raise RuntimeError(f"Persisted document {receipt.doc_id} could not be reloaded.")
        return detail

    def ingest_file(
        self,
        file_bytes: bytes,
        filename: str,
        *,
        model_name: str = "bilstm_crf",
        doc_type: Literal["invoice", "receipt", "report"] = "receipt",
        split: str | None = None,
    ) -> DocumentDetailResponse:
        """Persist uploaded PDF/image safely under upload_dir and run full extraction pipeline."""
        if not file_bytes:
            raise ValueError("Uploaded file is empty.")

        clean_name, ext = _sanitize_upload_filename(filename)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        upload_id = uuid4().hex[:12]
        saved_path = self.upload_dir / f"{upload_id}_{clean_name}"
        saved_path.write_bytes(file_bytes)
        stored_filename = _to_stored_filename(saved_path)

        try:
            tokens: list[str] = []
            bboxes: list[list[int]] = []
            confidences: list[float] = []
            layout_image: Image.Image | None = None
            ocr_image_path: Path | None = None

            if ext == ".pdf":
                pdf_res = extract_pdf(file_bytes)
                if pdf_res.ingestion_mode == "digital_pdf":
                    tokens = pdf_res.tokens
                    bboxes = pdf_res.bboxes
                    confidences = pdf_res.ocr_confidences
                    if pdf_res.page_png_bytes and model_name.strip().lower() == "layoutlmv3":
                        import io

                        with Image.open(io.BytesIO(pdf_res.page_png_bytes[0])) as img:
                            layout_image = img.convert("RGB")
                else:
                    for page_png in pdf_res.page_png_bytes:
                        ocr_res = self.ocr_adapter.extract_bytes(page_png)
                        tokens.extend(ocr_res.tokens)
                        bboxes.extend(ocr_res.bboxes)
                        confidences.extend(ocr_res.ocr_confidences)
                    if pdf_res.page_png_bytes and model_name.strip().lower() == "layoutlmv3":
                        import io

                        with Image.open(io.BytesIO(pdf_res.page_png_bytes[0])) as img:
                            layout_image = img.convert("RGB")
            else:
                ocr_res = self.ocr_adapter.extract_bytes(file_bytes)
                tokens = ocr_res.tokens
                bboxes = ocr_res.bboxes
                confidences = ocr_res.ocr_confidences
                ocr_image_path = saved_path

            if not tokens:
                raise ValueError(
                    f"No readable text tokens could be extracted from uploaded file '{clean_name}'."
                )

            return self.ingest_tokens(
                tokens,
                bboxes,
                filename=stored_filename,
                model_name=model_name,
                image_path=ocr_image_path,
                image=layout_image,
                source_type="upload",
                doc_type=doc_type,
                ocr_confidences=confidences,
                split=split,
                sample_id=f"upload_{upload_id}",
            )
        except Exception:
            if saved_path.exists():
                saved_path.unlink(missing_ok=True)
            raise
