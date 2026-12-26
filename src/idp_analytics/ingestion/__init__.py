"""Live PDF/image ingestion, OCR extraction, and local NER inference services."""

from idp_analytics.ingestion.ner_runner import LocalNERRunner, list_available_models
from idp_analytics.ingestion.ocr_adapter import (
    OCRAdapter,
    OCRPageResult,
    OCRUnavailableError,
    get_ocr_status,
)
from idp_analytics.ingestion.pdf_extractor import PDFExtractionResult, extract_pdf
from idp_analytics.ingestion.service import DocumentIngestionService, UnsupportedFileTypeError

__all__ = [
    "DocumentIngestionService",
    "LocalNERRunner",
    "OCRAdapter",
    "OCRPageResult",
    "OCRUnavailableError",
    "PDFExtractionResult",
    "UnsupportedFileTypeError",
    "extract_pdf",
    "get_ocr_status",
    "list_available_models",
]
