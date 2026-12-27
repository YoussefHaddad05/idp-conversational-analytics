"""PDF word/bounding-box extraction and rasterization fallback using PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from idp_analytics.data.reading_order import sort_reading_order


@dataclass(frozen=True)
class PDFExtractionResult:
    """Extracted reading-order tokens/bboxes for digital PDFs or PNG pages for scanned PDFs."""

    ingestion_mode: Literal["digital_pdf", "scanned_pdf"]
    tokens: list[str] = field(default_factory=list)
    bboxes: list[list[int]] = field(default_factory=list)
    ocr_confidences: list[float] = field(default_factory=list)
    page_numbers: list[int] = field(default_factory=list)
    page_png_bytes: list[bytes] = field(default_factory=list)


def extract_pdf(
    source: bytes | str | Path,
    *,
    line_y_tolerance: int = 12,
    render_dpi: int = 200,
    max_pages: int = 20,
) -> PDFExtractionResult:
    """Extract embedded text + [0, 1000] boxes from a digital PDF, or rasterize scanned pages."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - runtime environment safeguard
        raise RuntimeError("PyMuPDF (pymupdf) is required for PDF ingestion.") from exc

    file_data_err = getattr(fitz, "FileDataError", RuntimeError)
    try:
        doc = (
            fitz.open(stream=source, filetype="pdf")
            if isinstance(source, (bytes, bytearray))
            else fitz.open(str(source))
        )
    except (file_data_err, RuntimeError, OSError, ValueError) as exc:
        raise ValueError("Invalid or corrupted PDF file.") from exc

    try:
        all_tokens: list[str] = []
        all_bboxes: list[list[int]] = []
        all_confs: list[float] = []
        all_pages: list[int] = []
        rendered_pages: list[bytes] = []

        try:
            total_pages = min(len(doc), max_pages)
            for page_idx in range(total_pages):
                page = doc[page_idx]
                rect = page.rect
                width = float(rect.width) if rect.width > 0 else 1.0
                height = float(rect.height) if rect.height > 0 else 1.0
                raw_words = page.get_text("words") or []

                page_tokens: list[str] = []
                page_boxes: list[list[float]] = []
                for entry in raw_words:
                    if len(entry) < 5:
                        continue
                    x0, y0, x1, y1, text = entry[:5]
                    cleaned = str(text).strip()
                    if not cleaned:
                        continue
                    page_tokens.append(cleaned)
                    page_boxes.append([float(x0), float(y0), float(x1), float(y1)])

                if page_tokens:
                    sorted_doc = sort_reading_order(
                        page_tokens,
                        page_boxes,
                        line_y_tolerance=line_y_tolerance,
                        bbox_scale=1000,
                        image_size=(width, height),
                        already_normalized=False,
                    )
                    all_tokens.extend(sorted_doc.tokens)
                    all_bboxes.extend(sorted_doc.bboxes)
                    all_confs.extend([1.0] * len(sorted_doc.tokens))
                    all_pages.extend([page_idx + 1] * len(sorted_doc.tokens))

                # Always rasterize page 1 (or any scanned page) for LayoutLMv3 or OCR fallback.
                if page_idx == 0 or not page_tokens:
                    pix = page.get_pixmap(dpi=render_dpi, alpha=False)
                    rendered_pages.append(pix.tobytes("png"))
        except (file_data_err, RuntimeError, OSError) as exc:
            raise ValueError("Invalid or corrupted PDF file.") from exc

        if all_tokens:
            return PDFExtractionResult(
                ingestion_mode="digital_pdf",
                tokens=all_tokens,
                bboxes=all_bboxes,
                ocr_confidences=all_confs,
                page_numbers=all_pages,
                page_png_bytes=rendered_pages[:1],
            )

        if not rendered_pages:
            raise ValueError("PDF contains no extractable text or renderable pages.")

        return PDFExtractionResult(
            ingestion_mode="scanned_pdf",
            page_png_bytes=rendered_pages,
        )
    finally:
        doc.close()
