"""Lexical shape buckets that stand in for rare and unseen tokens in the HMM."""

from __future__ import annotations

import re

NUM = "[NUM]"
CURRENCY = "[CURRENCY]"
DATE = "[DATE]"
EMAIL = "[EMAIL]"
URL = "[URL]"
PHONE = "[PHONE]"
MIXED_ALNUM = "[MIXED_ALNUM]"
ALL_CAPS = "[ALL_CAPS]"
INIT_CAP = "[INIT_CAP]"
PUNCT = "[PUNCT]"
OTHER = "[OTHER]"

SHAPES: tuple[str, ...] = (
    NUM,
    CURRENCY,
    DATE,
    EMAIL,
    URL,
    PHONE,
    MIXED_ALNUM,
    ALL_CAPS,
    INIT_CAP,
    PUNCT,
    OTHER,
)

# Tokens of these shapes are always bucketed, even when frequent. A date seen three times as
# INVOICE_DATE says nothing about its next label, but as a known word it would veto DUE_DATE.
VALUE_SHAPES = frozenset({NUM, CURRENCY, DATE, EMAIL, URL, PHONE, MIXED_ALNUM})

_CURRENCY_SYMBOLS = "$€£¥"
_CURRENCY_CODES = frozenset(
    {"USD", "EUR", "GBP", "EGP", "SAR", "AED", "JPY", "CNY", "INR", "CHF", "CAD", "AUD"}
)

_EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_URL_RE = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)
_DATE_RE = re.compile(
    r"\d{1,2}([-/.])([A-Za-z]{3,9}|\d{1,2})\1(\d{4}|\d{2})"  # 23-Jan-2002, 23/01/2002
    r"|\d{4}([-/.])\d{1,2}\4\d{1,2}"  # 2002-01-23
)
_NUM_RE = re.compile(rf"[-+]?[{_CURRENCY_SYMBOLS}]?\d+([.,]\d+)*[%{_CURRENCY_SYMBOLS}]?")
_PHONE_RE = re.compile(r"[+(]?\d[\d()+.\-]*(x\d+)?")


def _is_phone(token: str) -> bool:
    if not _PHONE_RE.fullmatch(token.replace("+(", "(", 1)):
        return False
    # FATURA2 invoice numbers look like "2970-559", so short digit groups are not phones.
    min_digits = 7 if token[0] in "+(" else 9
    return sum(ch.isdigit() for ch in token) >= min_digits


def token_shape(token: str) -> str:
    """Map a token to its lexical shape bucket. The first matching rule wins."""
    core = token.strip().rstrip(",;:")
    if not core:
        return PUNCT

    if _EMAIL_RE.fullmatch(core):
        return EMAIL
    if _URL_RE.fullmatch(core):
        return URL
    if core.upper() in _CURRENCY_CODES or all(ch in _CURRENCY_SYMBOLS for ch in core):
        return CURRENCY
    if any(ch.isdigit() for ch in core):
        if _DATE_RE.fullmatch(core):
            return DATE
        if _NUM_RE.fullmatch(core):
            return NUM
        if _is_phone(core):
            return PHONE
        return MIXED_ALNUM

    first_letter = next((ch for ch in core if ch.isalpha()), None)
    if first_letter is None:
        return PUNCT
    if core.isupper():
        return ALL_CAPS
    if first_letter.isupper():
        return INIT_CAP
    return OTHER
