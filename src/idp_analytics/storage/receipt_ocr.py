"""Second pass over the original image, using only explicitly labeled amount rows."""

import os
import re
from functools import lru_cache
from pathlib import Path

from idp_analytics.storage.normalizer import Candidate
from idp_analytics.storage.receipt_spans import parse_amount, same_row

LABEL = re.compile(
    r"^\s*(grand\s*total|sub[\s-]*total|total|(?:sales\s+)?tax|tips?)\b[:\s]*(.*)$", re.I
)


@lru_cache(maxsize=1)
def _reader():
    cache = Path.home() / ".paddlex" / "official_models"
    det = Path(os.getenv("RECEIPT_DET_MODEL_DIR", cache / "PP-OCRv5_mobile_det"))
    rec = Path(os.getenv("RECEIPT_REC_MODEL_DIR", cache / "en_PP-OCRv5_mobile_rec"))
    if not det.is_dir() or not rec.is_dir():
        raise FileNotFoundError("Missing local PaddleOCR detection or recognition weights")

    from paddleocr import PaddleOCR

    return PaddleOCR(
        device="cpu",
        # Avoid the oneDNN PIR conversion error on the PP-OCRv5 CPU path.
        enable_mkldnn=False,
        cpu_threads=2,
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_detection_model_dir=str(det),
        text_recognition_model_name="en_PP-OCRv5_mobile_rec",
        text_recognition_model_dir=str(rec),
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def read_amounts(image_path: Path) -> list[Candidate]:
    """Read labeled monetary rows with PaddleOCR 3.x, keeping pages separate."""
    result = []
    for page in _reader().predict(str(image_path)):
        regions = [
            (tuple(map(int, box)), text, float(score))
            for box, text, score in zip(
                page["rec_boxes"], page["rec_texts"], page["rec_scores"], strict=True
            )
        ]
        result.extend(_page_amounts(regions))
    return result


def _page_amounts(regions) -> list[Candidate]:
    result = []
    for box, text, score in regions:
        match = LABEL.match(text)
        if not match:
            continue
        label, suffix = match.groups()
        key = re.sub(r"[\s-]", "", label.upper())
        field = {"GRANDTOTAL": "TOTAL", "TIP": "TIPS", "SALESTAX": "TAX"}.get(key, key)
        if suffix:
            amount = parse_amount(suffix)
        else:
            right = [
                (other[0], parse_amount(word), conf)
                for other, word, conf in regions
                if other[0] >= box[2] and same_row(box, other) and parse_amount(word) is not None
            ]
            if len(right) != 1:
                continue
            _, amount, confidence = right[0]
            score = min(score, confidence)
        if amount is not None:
            result.append(
                Candidate(field=field, amount=amount, context=key, confidence=score, source="ocr")
            )
    return result
