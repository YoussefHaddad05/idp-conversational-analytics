"""Aligned WildReceipt spans and conservative numeric parsing."""

import re
from decimal import Decimal
from itertools import pairwise
from statistics import mean

from pydantic import BaseModel

from idp_analytics.schemas import DocumentTokens

FIELDS = frozenset(
    [
        "STORE_NAME",
        "STORE_ADDR",
        "TEL",
        "DATE",
        "TIME",
        "PROD_ITEM",
        "PROD_QUANTITY",
        "PROD_PRICE",
        "SUBTOTAL",
        "TAX",
        "TIPS",
        "TOTAL",
    ]
)
CURRENCIES = {
    "$": "USD",
    "US$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "₹": "INR",
    "฿": "THB",
    "₫": "VND",
    "RM": "MYR",
    "RP": "IDR",
    "EC$": "XCD",
    "S$": "SGD",
    "C$": "CAD",
    "CAD$": "CAD",
    "A$": "AUD",
    "AUD$": "AUD",
}
_ISO_CURRENCIES = (
    "USD|EUR|GBP|CAD|AUD|INR|JPY|MYR|SGD|HKD|IDR|VND|THB|AED|CHF|XCD"
)
_SYMBOL_PREFIX_CURRENCIES = r"EC\$|US\$|CAD\$|AUD\$|C\$|A\$|S\$|[$€£¥₹฿₫]"
CURRENCY_RE = re.compile(
    rf"(?:{_SYMBOL_PREFIX_CURRENCIES}"
    rf"|(?<![A-Za-z])(?:{_ISO_CURRENCIES})(?![A-Za-z])"
    rf"|(?<=\d)(?:{_ISO_CURRENCIES})(?![A-Za-z])"
    rf"|(?<![A-Za-z])(?:RM|Rp)(?=\s*(?:[$€£¥₹฿₫+\-*]|\d|[.,]\d))"
    rf"|(?<=\d)\s*(?:RM|Rp)(?![A-Za-z]))",
    re.I,
)
_EDGE_CURRENCIES_START_RE = re.compile(
    rf"^(?:{_SYMBOL_PREFIX_CURRENCIES}|(?<![A-Za-z])(?:{_ISO_CURRENCIES}|RM|Rp)(?=\s*(?:[$€£¥₹฿₫+\-*]|\d|[.,])))+\s*",
    re.I,
)
_EDGE_CURRENCIES_END_RE = re.compile(
    rf"\s*(?:{_SYMBOL_PREFIX_CURRENCIES}|(?<=[\d\s])(?:{_ISO_CURRENCIES}|RM|Rp)(?![A-Za-z]))+$",
    re.I,
)
CENT = Decimal("0.01")


class AlignmentError(ValueError):
    """The receipt cannot safely be normalized until corrected."""


class Span(BaseModel):
    field: str
    text: str
    start: int
    end: int  # exclusive
    box: tuple[int, int, int, int] | None = None
    confidence: float | None = None
    merged: bool = False


def extract_currency_codes(text: str) -> list[str]:
    """Return normalized ISO currency codes detected in an amount string."""
    codes: list[str] = []
    for raw in CURRENCY_RE.findall(text):
        key = raw.strip().upper()
        codes.append(CURRENCIES.get(key, key))
    return codes


def parse_amount(text: str, *, currency: str | None = None) -> Decimal | None:
    """Reject ambiguous extra text, rates, invalid grouping and NUMERIC overflow."""
    value = text.strip()
    if not value or "%" in value:
        return None

    # Allow '*' tax/total markers outside amounts without touching interior operators
    value = value.strip("* \t")
    if not value:
        return None

    negative = value.startswith("(") and value.endswith(")")
    if negative:
        value = value[1:-1].strip()

    sign_prefix = ""
    if not negative and value[:1] in {"+", "-"} and (len(value) > 1 and not value[1].isdigit() and value[1] != "."):
        sign_prefix = value[0]
        value = value[1:].strip()

    token_codes = extract_currency_codes(value)
    eff_currency = token_codes[0] if len(set(token_codes)) == 1 else currency

    # Only strip currencies at the edges. Never join two independent numbers.
    prev = None
    while prev != value:
        prev = value
        value = _EDGE_CURRENCIES_START_RE.sub("", value).strip()
        value = _EDGE_CURRENCIES_END_RE.sub("", value).strip()
    value = value.strip("* \t")
    if sign_prefix and value and value[0] not in {"+", "-"}:
        value = f"{sign_prefix}{value}"

    value = re.sub(r"\s*([.,])\s*", r"\1", value)
    if negative and value.startswith(("+", "-")):
        return None

    keep_precision = False
    if re.fullmatch(
        r"[+-]?(?:\d{1,3}(?:\.\d{3}){2,})(?:,\d{1,2})?", value
    ) or re.fullmatch(r"[+-]?(?:\d{1,3}(?:\.\d{3})+|\d*),\d{1,2}", value):
        value = value.replace(".", "").replace(",", ".")
    elif (
        eff_currency in {"IDR", "VND"}
        and re.fullmatch(r"[+-]?\d{1,3}\.\d{3}", value)
    ):
        value = value.replace(".", "")
    elif re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?|[+-]?\.\d{1,2}", value):
        value = value.replace(",", "")
    elif re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{3}|[+-]?\.\d{3}", value):
        value = value.replace(",", "")
        keep_precision = True
    else:
        return None

    amount = Decimal(value)
    if amount.copy_abs() >= 10**10:
        return None
    signed = -amount if negative else amount
    return signed if keep_precision else signed.quantize(CENT)


def same_row(a, b) -> bool:
    return abs(a[1] + a[3] - b[1] - b[3]) <= 2 * max(5, 0.6 * min(a[3] - a[1], b[3] - b[1]))


def extract_spans(sample_id, tokens, tags, boxes, scores, flags, corrections):
    n = len(tokens)
    if not n or n != len(tags) or any(seq is not None and len(seq) != n for seq in (boxes, scores)):
        raise AlignmentError(
            f"{sample_id}: tokens={n}, tags={len(tags)}, "
            f"boxes={len(boxes) if boxes is not None else None}, "
            f"scores={len(scores) if scores is not None else None}"
        )
    if boxes is not None:
        try:
            DocumentTokens.validate_bboxes(boxes)
        except (ValueError, TypeError) as exc:
            raise AlignmentError(f"{sample_id}: invalid boxes") from exc
    if scores is not None and any(not 0 <= s <= 1 for s in scores):
        raise AlignmentError(f"{sample_id}: invalid confidence")
    spans = []
    i = 0
    while i < n:
        if tags[i] == "O":
            i += 1
            continue
        prefix, _, field = tags[i].partition("-")
        if prefix not in ("B", "I") or field not in FIELDS:
            raise AlignmentError(f"{sample_id}: unknown tag at {i}")
        if prefix == "I":
            flags.add("BIO_REPAIRED")
            corrections.append(f"Token {i}: I-{field} -> B-{field}")
        j = i + 1
        while j < n and tags[j] == f"I-{field}":
            j += 1
        box = None
        if boxes is not None:
            xs, ys, xe, ye = zip(*boxes[i:j], strict=True)
            box = min(xs), min(ys), max(xe), max(ye)
        spans.append(
            Span(
                field=field,
                text=" ".join(" ".join(tokens[i:j]).split()),
                start=i,
                end=j,
                box=box,
                confidence=mean(scores[i:j]) if scores is not None else None,
            )
        )
        i = j
    return spans


def merged_amounts(spans):
    for a, b in pairwise(spans):
        if a.field != b.field or a.field not in {"TOTAL", "SUBTOTAL", "TAX", "TIPS"}:
            continue
        if not a.box or not b.box or a.end != b.start or not same_row(a.box, b.box):
            continue
        if not 0 <= b.box[0] - a.box[2] <= max(5, a.box[3] - a.box[1]):
            continue
        if not re.fullmatch(r"[$€£]?\d+", a.text) or not re.fullmatch(r"[.,]\d\d", b.text):
            continue
        yield Span(
            field=a.field,
            text=a.text + b.text,
            start=a.start,
            end=b.end,
            box=(a.box[0], a.box[1], b.box[2], b.box[3]),
            merged=True,
            confidence=min(a.confidence, b.confidence) if a.confidence is not None else None,
        )


def _parse_quantity(raw: str) -> Decimal | None:
    cleaned = raw.strip().strip("xX×@*").strip()
    if not cleaned:
        return None
    if re.fullmatch(r"[+-]?\d{1,9},\d{1,3}", cleaned):
        cleaned = cleaned.replace(",", ".")
    elif not re.fullmatch(r"[+-]?\d{1,9}(?:\.\d{1,3})?", cleaned):
        return None
    return Decimal(cleaned)


def pair_items(spans, flags, *, currency: str | None = None):
    """Assign each price/quantity once to its closest matching product row."""
    from idp_analytics.schemas import ExtractedLineItem

    products = [s for s in spans if s.field == "PROD_ITEM"]
    rows = [[] for _ in products]
    for s in spans:
        if s.field not in ("PROD_QUANTITY", "PROD_PRICE"):
            continue

        if s.box:
            options = [
                (abs(s.box[1] + s.box[3] - item.box[1] - item.box[3]), i)
                for i, item in enumerate(products)
                if same_row(s.box, item.box)
            ]
            index = min(options)[1] if options else None
        else:
            # Product descriptions start rows. Keep consecutive prices on the same row.
            previous = next(
                (i for i in reversed(range(len(products))) if products[i].end <= s.start), None
            )
            following = next((i for i, item in enumerate(products) if item.start >= s.end), None)
            index = previous if previous is not None else following
            if (
                s.field == "PROD_QUANTITY"
                and following is not None
                and previous is not None
                and any(v.field == "PROD_PRICE" for v in rows[previous])
            ):
                index = following
        if index is not None:
            rows[index].append(s)
        else:
            flags.add("UNPAIRED_LINE_FIELD")
    items = []
    for item, row in zip(products, rows, strict=True):
        row.sort(key=lambda s: s.box[0] if s.box else s.start)
        prices = [
            parse_amount(s.text, currency=currency) for s in row if s.field == "PROD_PRICE"
        ]
        raw_qtys = [s.text for s in row if s.field == "PROD_QUANTITY"]
        qty = None
        if raw_qtys:
            parsed_qty = _parse_quantity(raw_qtys[0]) if len(raw_qtys) == 1 else None
            if parsed_qty is not None:
                qty = parsed_qty
            else:
                flags.add("INVALID_QUANTITY")
        unit = prices[0] if len(prices) == 2 else None
        total = prices[-1] if 1 <= len(prices) <= 2 else None
        if total is None or None in prices:
            flags.add("INCOMPLETE_LINE_ITEMS")
        if (
            qty is not None
            and unit is not None
            and total is not None
            and abs(unit * qty - total) > CENT
        ):
            flags.add("LINE_PRICE_MISMATCH")
        items.append(
            ExtractedLineItem(
                description=item.text, quantity=qty, unit_price=unit, line_total=total
            )
        )
    return items
