"""Pluggable CPU OCR adapter (PaddleOCR primary with optional EasyOCR fallback)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from idp_analytics.config import Settings, get_settings
from idp_analytics.data.reading_order import sort_reading_order


class OCRUnavailableError(RuntimeError):
    """Raised when no configured OCR backend is installed or ready."""


@dataclass(frozen=True)
class OCRPageResult:
    """Word-level tokens, normalized [0, 1000] boxes, and per-token confidences."""

    tokens: list[str]
    bboxes: list[list[int]]
    ocr_confidences: list[float]
    backend: str


def _resolve_pdx_cache_dir(settings: Settings | None = None) -> str | None:
    env_val = os.environ.get("PADDLE_PDX_CACHE_HOME", "").strip()
    if env_val:
        return env_val
    cfg = settings or get_settings()
    cfg_val = (cfg.paddle_pdx_cache_home or "").strip()
    if cfg_val:
        os.environ["PADDLE_PDX_CACHE_HOME"] = cfg_val
        return cfg_val
    return None


def _ensure_torch_loaded_before_paddle() -> None:
    """Avoid Windows shm.dll WinError 127 when torch loads after paddle DLLs."""
    with contextlib.suppress(Exception):
        import torch  # noqa: F401


def get_ocr_status(settings: Settings | None = None) -> dict[str, Any]:
    """Inspect OCR engine availability and PaddleX cache directory without forcing downloads."""
    cache_dir = _resolve_pdx_cache_dir(settings)
    has_paddleocr = importlib.util.find_spec("paddleocr") is not None
    has_paddle = importlib.util.find_spec("paddle") is not None
    has_easyocr = importlib.util.find_spec("easyocr") is not None

    if has_paddleocr and has_paddle:
        return {
            "available": True,
            "backend": "paddleocr",
            "cache_dir": cache_dir,
            "message": "PaddleOCR CPU backend ready.",
        }
    if has_easyocr:
        return {
            "available": True,
            "backend": "easyocr",
            "cache_dir": cache_dir,
            "message": "EasyOCR fallback backend ready.",
        }
    return {
        "available": False,
        "backend": None,
        "cache_dir": cache_dir,
        "message": "Neither PaddleOCR nor EasyOCR is installed.",
    }


@lru_cache(maxsize=1)
def _get_paddle_reader(cache_dir: str | None) -> Any:
    if cache_dir:
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", cache_dir)
    _ensure_torch_loaded_before_paddle()
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise OCRUnavailableError("PaddleOCR is not installed.") from exc

    return PaddleOCR(
        device="cpu",
        enable_mkldnn=False,
        cpu_threads=2,
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="en_PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


@lru_cache(maxsize=1)
def _get_easyocr_reader() -> Any:
    try:
        import easyocr
    except ImportError as exc:
        raise OCRUnavailableError("EasyOCR is not installed.") from exc
    return easyocr.Reader(["en"], gpu=False)


def _split_line_to_words(
    text: str,
    box: Sequence[float],
    score: float,
) -> list[tuple[str, list[float], float]]:
    """Split line-level OCR detections on whitespace with proportional X coordinates."""
    parts = [part for part in text.strip().split() if part]
    if not parts:
        return []
    x0, y0, x1, y1 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    if len(parts) == 1:
        return [(parts[0], [x0, y0, x1, y1], float(score))]

    total_chars = max(sum(len(part) for part in parts) + (len(parts) - 1), 1)
    width = max(x1 - x0, 0.0)
    cursor = 0
    out: list[tuple[str, list[float], float]] = []
    for part in parts:
        start_frac = cursor / total_chars
        end_frac = (cursor + len(part)) / total_chars
        wx0 = x0 + width * start_frac
        wx1 = x0 + width * end_frac
        out.append((part, [wx0, y0, max(wx0, wx1), y1], float(score)))
        cursor += len(part) + 1
    return out


def _normalize_detections(
    raw_lines: Sequence[tuple[str, Sequence[float], float]],
    *,
    image_size: tuple[int, int],
    backend: str,
    line_y_tolerance: int = 12,
) -> OCRPageResult:
    word_tokens: list[str] = []
    word_boxes: list[list[float]] = []
    word_scores: list[float] = []
    for text, box, score in raw_lines:
        for word, wbox, wscore in _split_line_to_words(text, box, score):
            word_tokens.append(word)
            word_boxes.append(wbox)
            word_scores.append(max(0.0, min(1.0, float(wscore))))

    if not word_tokens:
        return OCRPageResult(tokens=[], bboxes=[], ocr_confidences=[], backend=backend)

    indices = list(range(len(word_tokens)))
    sorted_doc = sort_reading_order(
        word_tokens,
        word_boxes,
        ner_tags=indices,
        line_y_tolerance=line_y_tolerance,
        bbox_scale=1000,
        image_size=image_size,
        already_normalized=False,
    )
    order = sorted_doc.ner_tags or indices
    sorted_confs = [word_scores[idx] for idx in order]
    return OCRPageResult(
        tokens=sorted_doc.tokens,
        bboxes=sorted_doc.bboxes,
        ocr_confidences=sorted_confs,
        backend=backend,
    )


class OCRAdapter:
    """Extracts reading-order word tokens, [0, 1000] boxes, and confidences from images."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        custom_runner: Callable[[Image.Image], Sequence[tuple[str, Sequence[float], float]]]
        | None = None,
        backend_name: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._custom_runner = custom_runner
        self._backend_name = backend_name

    def extract_image(self, image: Image.Image) -> OCRPageResult:
        """Run configured OCR backend against a PIL Image."""
        rgb = image.convert("RGB")
        image_size = rgb.size

        if self._custom_runner is not None:
            detections = list(self._custom_runner(rgb))
            return _normalize_detections(
                detections,
                image_size=image_size,
                backend=self._backend_name or "custom",
            )

        status = get_ocr_status(self.settings)
        if not status["available"]:
            raise OCRUnavailableError(status["message"])

        import numpy as np

        arr = np.asarray(rgb)
        if status["backend"] == "paddleocr":
            reader = _get_paddle_reader(status["cache_dir"])
            pages = list(reader.predict(arr))
            lines: list[tuple[str, Sequence[float], float]] = []
            for page in pages:
                raw_boxes = page.get("rec_boxes")
                raw_texts = page.get("rec_texts")
                raw_scores = page.get("rec_scores")
                boxes = list(raw_boxes) if raw_boxes is not None else []
                texts = list(raw_texts) if raw_texts is not None else []
                scores = list(raw_scores) if raw_scores is not None else []
                for box, text, score in zip(boxes, texts, scores, strict=False):
                    if str(text).strip():
                        lines.append((str(text), [float(c) for c in box[:4]], float(score)))
            return _normalize_detections(lines, image_size=image_size, backend="paddleocr")

        if status["backend"] == "easyocr":
            reader = _get_easyocr_reader()
            raw = reader.readtext(arr)
            lines = []
            for quad, text, score in raw:
                if not str(text).strip():
                    continue
                xs = [float(pt[0]) for pt in quad]
                ys = [float(pt[1]) for pt in quad]
                lines.append((str(text), [min(xs), min(ys), max(xs), max(ys)], float(score)))
            return _normalize_detections(lines, image_size=image_size, backend="easyocr")

        raise OCRUnavailableError("No OCR backend available.")

    def extract_bytes(self, image_bytes: bytes) -> OCRPageResult:
        """Decode image bytes safely and run OCR extraction."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.load()
                return self.extract_image(img)
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise ValueError("Invalid or corrupted image file.") from exc

    def extract_path(self, image_path: str | Path) -> OCRPageResult:
        """Load image from path and run OCR extraction."""
        try:
            with Image.open(image_path) as img:
                img.load()
                return self.extract_image(img)
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise ValueError("Invalid or corrupted image file.") from exc
