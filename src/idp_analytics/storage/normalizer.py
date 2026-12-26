"""Normalize one receipt. No database writes. Monetary differences are signed."""

import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from statistics import mean
from typing import Literal
from uuid import UUID, uuid5

from pydantic import BaseModel, Field

from idp_analytics.schemas import ExtractedInvoice
from idp_analytics.storage.receipt_spans import (
    CENT,
    Span,
    extract_currency_codes,
    extract_spans,
    merged_amounts,
    pair_items,
    parse_amount,
    same_row,
)

RECEIPT_NAMESPACE = UUID("79a13d24-5df6-47ca-9079-6d1cb2bfc081")
_MIN_RECEIPT_YEAR = 1980
_BASE_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%m/%d/%y",
    "%d-%m-%Y",
    "%d %b %Y",
    "%b %d, %Y",
)
_EXTRA_DATE_FORMATS = (
    "%Y.%m.%d",
    "%d.%m.%Y",
    "%m.%d.%Y",
    "%d.%m.%y",
    "%m.%d.%y",
    "%d/%m/%y",
    "%m-%d-%Y",
    "%d-%m-%y",
    "%m-%d-%y",
    "%d %b %y",
    "%d %B %Y",
    "%d %B %y",
    "%b %d %Y",
    "%b %d %y",
    "%B %d %Y",
    "%B %d %y",
    "%b %d, %y",
    "%B %d, %Y",
    "%B %d, %y",
)
_LEADING_WEEKDAY_RE = re.compile(
    r"^(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|"
    r"Mon|Tue|Wed|Thu|Fri|Sat|Sun)\.?(?=\d|[A-Za-z]{3,}|\s)",
    re.I,
)
_TRAILING_DAY_OR_AT_RE = re.compile(
    r"(?:\((?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*\)|"
    r"(?<=\d)(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|"
    r"Mon|Tue|Wed|Thu|Fri|Sat|Sun|at))$",
    re.I,
)
_SEPT_RE = re.compile(r"\bSept\b|(?<=\d)Sept(?=[\d'\s,-]|$)", re.I)
_LETTER_DIGIT_SPLIT_RE = re.compile(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")
_ADJACENT_CURRENCY_CODE_RE = re.compile(
    r"(?:EC\$|US\$|CAD\$|AUD\$|C\$|A\$|S\$|(?<![A-Za-z])(?:USD|EUR|GBP|CAD|AUD|INR|JPY|MYR|SGD|HKD|IDR|VND|THB|AED|CHF|XCD)(?![A-Za-z]))",
    re.I,
)
FINANCIAL = ("SUBTOTAL", "TAX", "TIPS", "TOTAL")
CONTEXT = re.compile(
    r"change|cash|visa|mastercard|amex|tender|swiped|balance\s*due|"
    r"grand\s*total|sub[\s-]*total|total|tips?|tax",
    re.I,
)


def receipt_id(sample_id: str) -> str:
    if not sample_id.strip():
        raise ValueError("sample_id is required")
    return str(uuid5(RECEIPT_NAMESPACE, sample_id))


class Candidate(BaseModel):
    field: str
    amount: Decimal
    context: str = ""
    confidence: float | None = Field(default=None, ge=0, le=1)
    start: int | None = None
    merged: bool = False
    source: Literal["model", "ocr"] = "model"


class NormalizedReceipt(ExtractedInvoice):
    upload_timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    doc_id: str
    sample_id: str
    estimated_total: Decimal | None = None
    line_items_sum: Decimal | None = None
    reconciliation_diff: Decimal | None = None
    math_reconciled: bool | None = None
    verification_status: Literal["VERIFIED", "UNVERIFIED"] = "UNVERIFIED"
    anomaly_flags: list[str] = Field(default_factory=list)
    corrections: list[str] = Field(default_factory=list)
    original_spans: list[Span] = Field(default_factory=list)
    candidates: list[Candidate] = Field(default_factory=list)
    ocr_recheck: Literal["NOT_REQUIRED", "UNAVAILABLE", "FAILED", "COMPLETED"] = "NOT_REQUIRED"


def _context(text):
    matches = CONTEXT.findall(text)
    return re.sub(r"[\s-]", "", matches[-1]).upper() if matches else ""


def _candidates(spans, tokens, boxes, flags, *, currency: str | None = None):
    for span in [*spans, *merged_amounts(spans)]:
        if span.field not in FINANCIAL:
            continue
        amount = parse_amount(span.text, currency=currency)
        if amount is None:
            flags.add("INVALID_AMOUNT")
            continue
        before = []
        for i in range(span.start - 1, max(-1, span.start - 6), -1):
            if parse_amount(tokens[i]) is not None:
                break
            if boxes is not None and not same_row(span.box, boxes[i]):
                break
            before.insert(0, tokens[i])
        yield Candidate(
            field=span.field,
            amount=amount,
            context=_context(" ".join(before)),
            confidence=span.confidence,
            start=span.start,
            merged=span.merged,
        )


def _parse_temporal(value, formats):
    for fmt in formats:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def _clean_date_candidate(raw: str) -> str:
    cleaned = raw.strip().replace("´", "'").replace("’", "'").replace("`", "'")
    cleaned = cleaned.strip(",:;/-.*() \t")
    cleaned = _LEADING_WEEKDAY_RE.sub("", cleaned).strip(",:;/-.*() \t")
    cleaned = _TRAILING_DAY_OR_AT_RE.sub("", cleaned).strip(",:;/-.*() \t")
    cleaned = _SEPT_RE.sub("Sep", cleaned)
    # Normalize glued letter/digit transitions (e.g. 29Jan-2017, May.24'17, 14Jan'18, Nov15,2016)
    spaced = _LETTER_DIGIT_SPLIT_RE.sub(" ", cleaned)
    spaced = re.sub(r"[-.,]+", lambda m: " " if re.search(r"[A-Za-z]", cleaned) else m.group(0), spaced)
    spaced = spaced.replace("'", " ")
    return " ".join(spaced.split())


def _is_valid_receipt_date(dt: datetime | None) -> bool:
    if dt is None:
        return False
    max_year = datetime.now(UTC).year + 1
    return _MIN_RECEIPT_YEAR <= dt.year <= max_year


def _parse_receipt_date(value: str, date_spans: Sequence[Span] = ()) -> datetime | None:
    candidates = [s.text for s in date_spans if s.text.strip()]
    if value.strip() and value.strip() not in candidates:
        candidates.append(value.strip())

    # 1. Preserve original format precedence cleanly so valid dates never flip month/day
    for cand in candidates:
        dt = _parse_temporal(cand.strip(), _BASE_DATE_FORMATS)
        if _is_valid_receipt_date(dt):
            return dt

    # 2. Try cleaned punctuation/month-name/2-digit/dot formats
    for cand in candidates:
        stripped = cand.strip().strip(",:;/-.*() \t")
        dt = _parse_temporal(stripped, (*_BASE_DATE_FORMATS, *_EXTRA_DATE_FORMATS))
        if _is_valid_receipt_date(dt):
            return dt
        cleaned = _clean_date_candidate(cand)
        if cleaned and cleaned != stripped:
            dt = _parse_temporal(cleaned, (*_BASE_DATE_FORMATS, *_EXTRA_DATE_FORMATS))
            if _is_valid_receipt_date(dt):
                return dt
    return None


def _assemble_store_name(spans: Sequence[Span]) -> str | None:
    seen_spans: set[str] = set()
    unique_spans: list[str] = []
    for span in spans:
        cleaned = " ".join(span.text.split())
        key = cleaned.lower()
        if cleaned and key not in seen_spans:
            seen_spans.add(key)
            unique_spans.append(cleaned)
    if not unique_spans:
        return None
    words: list[str] = []
    for word in " ".join(unique_spans).split():
        if not words or word.lower() != words[-1].lower():
            words.append(word)
    return " ".join(words) or None


def _detect_currency_codes(
    spans: Sequence[Span],
    tokens: Sequence[str],
    bboxes: Sequence[Sequence[int]] | None,
) -> set[str]:
    from idp_analytics.storage.receipt_spans import CURRENCIES

    codes: set[str] = set()
    for s in spans:
        if s.field in (*FINANCIAL, "PROD_PRICE"):
            codes.update(extract_currency_codes(s.text))
            if s.start > 0:
                prev_tok = tokens[s.start - 1]
                if bboxes is None or s.box is None or same_row(s.box, bboxes[s.start - 1]):
                    for match in _ADJACENT_CURRENCY_CODE_RE.findall(prev_tok):
                        key = match.strip().upper()
                        codes.add(CURRENCIES.get(key, key))
    return codes


def _context_priority(field: str, context: str) -> int:
    if field == "TOTAL":
        if context == "GRANDTOTAL":
            return 3
        if context == "TOTAL":
            return 2
        if context in ("TAX", "TIP", "TIPS", "SUBTOTAL"):
            return -1
        return 0
    if field == "TIPS":
        if context in ("TIP", "TIPS"):
            return 2
        if context in ("TOTAL", "SUBTOTAL", "TAX"):
            return -1
        return 0
    if context == field:
        return 2
    if context in ("GRANDTOTAL", "TOTAL", "SUBTOTAL", "TAX", "TIP", "TIPS"):
        return -1
    return 0


def _best(options, field: str = "TOTAL"):
    return max(
        options,
        key=lambda c: (
            _context_priority(field, c.context),
            c.merged,
            c.confidence or 0,
            c.start or 0,
        ),
        default=None,
    )


def _diff(values, item_sum):
    sub, tax, tip, total = values
    base = sub if sub is not None else item_sum
    if total is None or base is None:
        return None
    return total - base - (tax or 0) - (tip or 0)


def _review_image(path, reader, flags):
    if not path or not Path(path).is_file():
        flags.add("OCR_UNAVAILABLE")
        return "UNAVAILABLE", []
    try:
        if reader is None:
            from idp_analytics.storage.receipt_ocr import read_amounts

            reader = read_amounts
        values = list(reader(Path(path)))
        for c in values:
            if c.field not in FINANCIAL or parse_amount(str(c.amount)) is None:
                raise ValueError("invalid OCR result")
            c.source = "ocr"
        return "COMPLETED", values
    except (ImportError, FileNotFoundError):
        flags.add("OCR_UNAVAILABLE")
        return "UNAVAILABLE", []
    except Exception:
        # Refuse to replace printed values on an OCR engine or image error.
        flags.add("OCR_FAILED")
        return "FAILED", []


def normalize_receipt(
    sample_id: str,
    tokens: Sequence[str],
    bio_tags: Sequence[str],
    bboxes: Sequence[Sequence[int]] | None = None,
    confidences: Sequence[float] | None = None,
    *,
    image_path: str | Path | None = None,
    ocr_reader: Callable[[Path], Sequence[Candidate]] | None = None,
    source: Literal["upload", "wildreceipt"] = "wildreceipt",
    filename: str | None = None,
    confidence_threshold: float = 0.8,
    extraction_model: str = "layoutlmv3",
) -> NormalizedReceipt:
    """Use normalized boxes, aligned BIO tags and optional extraction confidences.

    A positive difference means the printed total exceeds the observed components.
    Unknown taxes or tips stay null. Missing evidence never creates a confirmed amount.
    """
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be in [0, 1]")
    flags, corrections = set(), []
    spans = extract_spans(sample_id, tokens, bio_tags, bboxes, confidences, flags, corrections)
    by_field = defaultdict(list)
    for s in spans:
        by_field[s.field].append(s)

    def text(key):
        return " ".join(s.text for s in by_field[key])

    codes = _detect_currency_codes(spans, tokens, bboxes)
    inferred_currency = next(iter(codes)) if len(codes) == 1 else None

    date = _parse_receipt_date(text("DATE"), by_field["DATE"])
    time = _parse_temporal(
        text("TIME").upper().replace(" ", ""), ("%H:%M:%S", "%H:%M", "%I:%M%p", "%I:%M:%S%p")
    )
    if date is None:
        flags.add("MISSING_DATE")
    items = pair_items(spans, flags, currency=inferred_currency)
    item_sum = None
    if (
        items
        and "UNPAIRED_LINE_FIELD" not in flags
        and all(i.line_total is not None for i in items)
    ):
        item_sum = sum(i.line_total for i in items)
    candidates = list(_candidates(spans, tokens, bboxes, flags, currency=inferred_currency))
    # Untagged cash and change can support an estimate but never a confirmed total.
    for i, token in enumerate(tokens):
        if not i or bio_tags[i] != "O" or _context(tokens[i - 1]) not in {"CASH", "CHANGE"}:
            continue
        if bboxes is not None and not same_row(bboxes[i - 1], bboxes[i]):
            continue
        amount = parse_amount(token)
        if amount is not None:
            candidates.append(
                Candidate(field="PAYMENT", amount=amount, context=_context(tokens[i - 1]), start=i)
            )
    options = defaultdict(list)
    payments = {}
    if len(by_field["TOTAL"]) > 1:
        flags.add("DUPLICATE_TOTAL_SPAN")
    for c in candidates:
        if c.context in {
            "CHANGE",
            "CASH",
            "VISA",
            "MASTERCARD",
            "AMEX",
            "TENDER",
            "SWIPED",
            "BALANCEDUE",
        }:
            payments[c.context] = c.amount
            flags.add("PAYMENT_TOTAL_FILTERED")
            corrections.append(f"Excluded {c.amount} at token {c.start}: {c.context}")
        else:
            options[c.field].append(c)
    chosen = [_best(options[k], k) for k in FINANCIAL]
    values = [c.amount if c else None for c in chosen]
    sub, tax, tip, total = values
    diff = _diff(values, item_sum)
    line_error = sub is not None and item_sum is not None and abs(item_sum - sub) > CENT
    recheck = "NOT_REQUIRED"
    extra = []
    if (diff is not None and abs(diff) > CENT) or line_error or "LINE_PRICE_MISMATCH" in flags:
        recheck, extra = _review_image(image_path, ocr_reader, flags)
        candidates.extend(extra)

    # Consider only corrections backed by existing evidence. Never solve for a missing field.
    alternatives = []
    if total is not None:
        if sub is not None and sub > total and (tax or 0) + (tip or 0) > CENT:
            alternatives.append(([total, tax, tip, sub], "Swapped SUBTOTAL and TOTAL"))
        for index, field in enumerate(FINANCIAL):
            if values[index] is None:
                continue
            for c in options[field] + [a for a in extra if a.field == field]:
                if c.amount == values[index]:
                    continue
                trial = values.copy()
                trial[index] = c.amount
                # A second OCR reading must agree with the math and have credible confidence.
                if c.source == "ocr" and (c.confidence or 0) < confidence_threshold:
                    continue
                if (
                    c.source == "model"
                    and (
                        chosen[index].context == "GRANDTOTAL"
                        or (c.confidence is not None and c.confidence < confidence_threshold)
                    )
                    and not any(
                        a.field == field
                        and a.amount == c.amount
                        and (a.confidence or 0) >= confidence_threshold
                        for a in extra
                    )
                ):
                    continue
                alternatives.append((trial, f"{field}: {values[index]} -> {c.amount} ({c.source})"))
    valid = {}
    for trial, reason in alternatives:
        delta = _diff(trial, item_sum)
        # Do not contradict a strong independent re-reading of the printed field.
        if any(
            a.confidence is not None
            and a.confidence >= confidence_threshold
            and values[FINANCIAL.index(a.field)] == a.amount
            and trial[FINANCIAL.index(a.field)] != a.amount
            for a in extra
        ):
            continue
        if delta is None or abs(delta) > CENT:
            continue
        if trial[0] is not None and (
            (
                abs(trial[0]) > abs(trial[3]) + CENT
                if (trial[0] < 0 and trial[3] < 0)
                else trial[0] > trial[3]
            )
            or (item_sum is not None and abs(trial[0] - item_sum) > CENT)
        ):
            continue
        valid[tuple(trial)] = reason
    if (diff is not None and abs(diff) > CENT) or line_error:
        if len(valid) == 1:
            values, reason = next(iter(valid.items()))
            corrections.append(reason + ": arithmetic confirmed")
            sub, tax, tip, total = values
            diff = _diff(values, item_sum)
        elif len(valid) > 1:
            flags.add("AMBIGUOUS_CORRECTION")
    for c in chosen:
        if c and c.merged and c.amount == values[FINANCIAL.index(c.field)]:
            corrections.append(f"Merged adjacent {c.field} fragments at token {c.start}")
    if len({c.amount for c in options["TOTAL"]}) > 1:
        corrections.append(f"Selected TOTAL {total} using context, geometry and reconciliation")
        if diff is None and not chosen[-1].merged and chosen[-1].context != "GRANDTOTAL":
            flags.add("AMBIGUOUS_TOTAL")

    estimate = None
    if total is None:
        flags.add("MISSING_TOTAL")
        if "CASH" in payments and "CHANGE" in payments and payments["CASH"] >= payments["CHANGE"]:
            estimate = payments["CASH"] - payments["CHANGE"]
    if sub is not None and item_sum is not None and abs(item_sum - sub) > CENT:
        flags.add("LINE_SUM_MISMATCH")
    if diff is not None and abs(diff) > CENT:
        flags.add("MATH_MISMATCH")
    if sub is not None and total is not None:
        if sub < 0 and total < 0:
            if abs(sub) > abs(total) + CENT:
                flags.add("SUBTOTAL_GT_TOTAL")
        elif sub > total:
            flags.add("SUBTOTAL_GT_TOTAL")
    reconciled = None if diff is None else abs(diff) <= CENT
    if flags & {"LINE_SUM_MISMATCH", "LINE_PRICE_MISMATCH", "SUBTOTAL_GT_TOTAL"}:
        reconciled = False

    if len(codes) > 1:
        flags.add("CURRENCY_CONFLICT")
    scores = {
        k: mean(s.confidence for s in group)
        for k, group in by_field.items()
        if group and confidences is not None
    }
    if scores and (
        mean(confidences) < confidence_threshold
        or any(v < confidence_threshold for v in scores.values())
    ):
        flags.add("LOW_CONFIDENCE")
    informational = {"BIO_REPAIRED", "PAYMENT_TOTAL_FILTERED", "DUPLICATE_TOTAL_SPAN"}
    review = bool(flags - informational)
    return NormalizedReceipt(
        doc_id=receipt_id(sample_id),
        sample_id=sample_id,
        filename=filename or sample_id,
        raw_text=" ".join(tokens),
        source=source,
        extraction_model=extraction_model,
        seller_name=_assemble_store_name(by_field["STORE_NAME"]),
        seller_address=text("STORE_ADDR") or None,
        seller_phone=text("TEL") or None,
        invoice_date=date.date() if date else None,
        receipt_time=time.time().isoformat() if time else None,
        line_items=items,
        subtotal=sub,
        tax_amount=tax,
        tip_amount=tip,
        total_amount=total,
        estimated_total=estimate,
        currency=next(iter(codes)) if len(codes) == 1 else None,
        line_items_sum=item_sum,
        reconciliation_diff=diff,
        math_reconciled=reconciled,
        original_spans=spans,
        candidates=candidates,
        anomaly_flags=sorted(flags),
        corrections=corrections,
        ocr_recheck=recheck,
        needs_review=review,
        status="needs_review" if review else "processed",
        verification_status="VERIFIED" if reconciled and not review else "UNVERIFIED",
        avg_confidence=mean(confidences) if confidences is not None else 0.0,
        field_confidences=scores,
    )


def to_chroma_metadata(receipt: NormalizedReceipt) -> dict[str, str | float | bool]:
    fields = (
        "doc_id",
        "doc_type",
        "sample_id",
        "seller_name",
        "invoice_date",
        "total_amount",
        "tax_amount",
        "tip_amount",
        "currency",
        "needs_review",
        "verification_status",
        "subtotal",
        "math_reconciled",
        "reconciliation_diff",
        "line_items_sum",
    )
    out = {}
    for key in fields:
        value = getattr(receipt, key)
        if value is not None:
            out[key] = (
                float(value)
                if isinstance(value, Decimal)
                else (value.isoformat() if key == "invoice_date" else value)
            )
    if receipt.anomaly_flags:
        out["anomaly_flags"] = ",".join(receipt.anomaly_flags)
    return out


def to_chroma_document(receipt: NormalizedReceipt) -> str:
    header = "\n".join(f"{k}: {v}" for k, v in to_chroma_metadata(receipt).items())
    return f"{header}\nOriginal receipt:\n{receipt.raw_text}"
