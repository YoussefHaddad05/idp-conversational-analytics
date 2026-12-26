from contextlib import nullcontext
from decimal import Decimal as D
from uuid import uuid5

import pytest

from idp_analytics.storage import receipt_ocr
from idp_analytics.storage.normalizer import (
    RECEIPT_NAMESPACE,
    Candidate,
    normalize_receipt,
    parse_amount,
    to_chroma_document,
    to_chroma_metadata,
)
from idp_analytics.storage.postgres.ingestion_log import (
    CorrectionEvidence,
    RecurringAlignmentError,
    normalize_for_batch,
    token_digest,
)
from idp_analytics.storage.receipt_spans import AlignmentError


@pytest.mark.parametrize(
    "text,value",
    [
        ("USD$1,234.50", "1234.50"),
        ("4.50 EUR", "4.50"),
        ("€1.234,56", "1234.56"),
        ("$0.00", "0"),
        ("(5.20)", "-5.20"),
        ("TOTAL", None),
        ("10%", None),
        ("1.2.3", None),
        ("$", None),
        ("12 45", None),
        ("NaN", None),
        ("1e2", None),
    ],
)
def test_amount(text, value):
    assert parse_amount(text) == (D(value) if value else None)


def test_payment_context_and_metadata():
    r = normalize_receipt(
        "A",
        [
            "2026-12-25",
            "15.00",
            "1.50",
            "2.00",
            "TOTAL",
            "$18.50",
            "CASH",
            "20.00",
            "CHANGE",
            "1.50",
        ],
        ["B-DATE", "B-SUBTOTAL", "B-TAX", "B-TIPS", "O", "B-TOTAL", "O", "B-TOTAL", "O", "B-TOTAL"],
        confidences=[0.99] * 10,
    )
    assert r.doc_id == str(uuid5(RECEIPT_NAMESPACE, "A"))
    assert r.total_amount == D("18.50") and r.math_reconciled and not r.needs_review
    assert "DUPLICATE_TOTAL_SPAN" in r.anomaly_flags and len(r.corrections) >= 2
    meta = to_chroma_metadata(r)
    assert meta["total_amount"] == 18.5 and meta["invoice_date"] == "2026-12-25"
    assert all(isinstance(v, (str, bool, int, float)) for v in meta.values())
    assert "CASH" in to_chroma_document(r)


def test_cash_estimate_excluded():
    r = normalize_receipt("B", ["Cash", "20", "Change", "1.50"], ["O", "B-TOTAL", "O", "B-TOTAL"])
    assert r.total_amount is None and r.estimated_total == D("18.50")
    assert "total_amount" not in to_chroma_metadata(r) and r.needs_review


def test_unknown_tax():
    r = normalize_receipt("A", ["15", "16.50"], ["B-SUBTOTAL", "B-TOTAL"])
    assert r.tax_amount is None and r.reconciliation_diff == D("1.50") and r.needs_review


def test_merge_and_repair():
    r = normalize_receipt(
        "A", ["18", ".50"], ["I-TOTAL", "B-TOTAL"], [[10, 0, 30, 20], [33, 0, 45, 20]]
    )
    assert len(r.original_spans) == 2 and len(r.candidates) == 3
    assert r.total_amount == D("18.50") and "BIO_REPAIRED" in r.anomaly_flags


def test_pair_columns_and_geometry():
    r = normalize_receipt(
        "A",
        ["Tea", "Cake", "2", "10", "5", "3", "13"],
        [
            "B-PROD_ITEM",
            "B-PROD_ITEM",
            "B-PROD_QUANTITY",
            "B-PROD_PRICE",
            "B-PROD_PRICE",
            "B-PROD_PRICE",
            "B-TOTAL",
        ],
        [
            [0, 0, 25, 20],
            [0, 60, 25, 80],
            [30, 0, 50, 20],
            [90, 0, 100, 20],
            [60, 1, 80, 21],
            [90, 60, 100, 80],
            [90, 100, 100, 120],
        ],
    )
    assert r.line_items[0].unit_price == 5 and r.line_items[0].line_total == 10
    assert r.line_items[1].line_total == 3 and r.line_items_sum == 13 and r.math_reconciled


def test_one_column_does_not_multiply():
    r = normalize_receipt(
        "A",
        ["2", "Coffee", "5", "10"],
        ["B-PROD_QUANTITY", "B-PROD_ITEM", "B-PROD_PRICE", "B-TOTAL"],
    )
    assert r.line_items_sum == 5 and r.reconciliation_diff == 5 and not r.math_reconciled


def test_swapped():
    r = normalize_receipt(
        "A", ["18.50", "1.50", "2", "15"], ["B-SUBTOTAL", "B-TAX", "B-TIPS", "B-TOTAL"]
    )
    assert r.total_amount == D("18.50") and r.subtotal == 15 and r.math_reconciled


@pytest.mark.parametrize(
    "total,score,expected",
    [("18.51", 0.99, "18.51"), ("18.52", 0.99, "18.50"), ("18.52", 0.45, "18.52")],
)
def test_retry_once(tmp_path, total, score, expected):
    path = tmp_path / "receipt.png"
    path.touch()
    calls = []

    def reader(p):
        calls.append(p)
        return [Candidate(field="TOTAL", amount=D("18.50"), confidence=score)]

    r = normalize_receipt(
        "A",
        ["2026-01-01", "15", "1.50", "2", total],
        ["B-DATE", "B-SUBTOTAL", "B-TAX", "B-TIPS", "B-TOTAL"],
        image_path=path,
        ocr_reader=reader,
    )
    assert calls == ([] if total == "18.51" else [path])
    assert r.total_amount == D(expected)
    assert (r.verification_status == "UNVERIFIED") == (expected == "18.52")


def test_paddleocr_rows(monkeypatch, tmp_path):
    class Reader:
        def predict(self, path):
            assert path == str(tmp_path / "receipt.png")
            yield {
                "rec_boxes": [[0, 0, 40, 15], [80, 0, 99, 15], [0, 30, 99, 45]],
                "rec_texts": ["Grand Total", "$18.50", "Tax: $1.50"],
                "rec_scores": [0.96, 0.98, 0.94],
            }

    monkeypatch.setattr(receipt_ocr, "_reader", Reader)
    results = receipt_ocr.read_amounts(tmp_path / "receipt.png")
    assert [(c.field, c.amount, c.confidence) for c in results] == [
        ("TOTAL", D("18.50"), 0.96),
        ("TAX", D("1.50"), 0.94),
    ]


def test_missing_paddle_weights_preserve_total(monkeypatch, tmp_path):
    monkeypatch.setenv("RECEIPT_DET_MODEL_DIR", str(tmp_path / "missing"))
    receipt_ocr._reader.cache_clear()
    path = tmp_path / "receipt.png"
    path.touch()
    receipt = normalize_receipt("A", ["15", "18.52"], ["B-SUBTOTAL", "B-TOTAL"], image_path=path)
    assert receipt.ocr_recheck == "UNAVAILABLE"
    assert receipt.total_amount == D("18.52") and receipt.needs_review


class Log:
    autocommit = True

    def __init__(self):
        self.events = []

    def transaction(self):
        return nullcontext()

    def execute(self, sql, args):
        if sql.startswith("INSERT"):
            self.events.append((args[4], args[2], args[3]))
        return self

    def fetchone(self):
        return self.events[-1] if self.events else None


def test_persistent_retry():
    db = Log()
    tokens = ["Total", "3"]
    with pytest.raises(AlignmentError):
        normalize_receipt("A", tokens, ["O"])
    assert normalize_for_batch(db, "1", "A", tokens, ["O"]) is None
    with pytest.raises(RecurringAlignmentError):
        normalize_for_batch(db, "2", "A", tokens, ["O", "B-TOTAL"])
    evidence = CorrectionEvidence(
        kind="retag", reference="run-3", token_digest=token_digest(tokens)
    )
    assert (
        normalize_for_batch(db, "3", "A", tokens, ["O", "B-TOTAL"], evidence=evidence).total_amount
        == 3
    )
    assert [e[0] for e in db.events] == ["PENDING_FIX", "PENDING_FIX", "RESOLVED"]


def test_contradictory_reread_keeps_printed_total(tmp_path):
    path = tmp_path / "receipt.png"
    path.touch()
    r = normalize_receipt(
        "A",
        ["2026-12-25", "15", "1.50", "2", "18.50", "GrandTotal", "18.52"],
        ["B-DATE", "B-SUBTOTAL", "B-TAX", "B-TIPS", "B-TOTAL", "O", "B-TOTAL"],
        image_path=path,
        ocr_reader=lambda _: [Candidate(field="TOTAL", amount=D("18.52"), confidence=0.99)],
    )
    assert r.total_amount == D("18.52") and r.verification_status == "UNVERIFIED"
    assert "MATH_MISMATCH" in r.anomaly_flags and r.needs_review


def test_missing_image_preserves_disputed_amount():
    r = normalize_receipt(
        "A", ["15", "1.50", "2", "18.52"], ["B-SUBTOTAL", "B-TAX", "B-TIPS", "B-TOTAL"]
    )
    assert r.total_amount == D("18.52") and r.ocr_recheck == "UNAVAILABLE"
    assert r.needs_review and r.reconciliation_diff == D("0.02")


def test_fallback_quantity_prefix_and_cash_without_tags():
    r = normalize_receipt(
        "A",
        ["1", "Tea", "3", "2", "Milk", "4", "Cash", "10", "Change", "3"],
        ["B-PROD_QUANTITY", "B-PROD_ITEM", "B-PROD_PRICE"] * 2 + ["O"] * 4,
    )
    assert [i.quantity for i in r.line_items] == [1, 2]
    assert r.total_amount is None and r.estimated_total == r.line_items_sum == 7


def test_unrelated_boxes_and_bad_alignment():
    r = normalize_receipt("A", ["18", ".50"], ["B-TOTAL"] * 2, [[10, 0, 30, 20], [31, 50, 45, 60]])
    assert all(not c.merged for c in r.candidates)
    assert r.needs_review
    with pytest.raises(AlignmentError):
        normalize_receipt("A", ["3"], ["B-TOTAL"], bboxes=[])


def test_retag_cannot_change_input():
    db = Log()
    assert normalize_for_batch(db, "1", "A", ["first"], []) is None
    evidence = CorrectionEvidence(
        kind="retag", reference="run", token_digest=token_digest(["other"])
    )
    with pytest.raises(RecurringAlignmentError):
        normalize_for_batch(db, "2", "A", ["other"], ["O"], evidence=evidence)


def test_two_prices_stay_on_previous_row_without_boxes():
    r = normalize_receipt(
        "A",
        ["Coffee", "2", "5", "10", "Cake", "4", "14"],
        [
            "B-PROD_ITEM",
            "B-PROD_QUANTITY",
            "B-PROD_PRICE",
            "B-PROD_PRICE",
            "B-PROD_ITEM",
            "B-PROD_PRICE",
            "B-TOTAL",
        ],
    )
    assert r.line_items[0].unit_price == 5 and r.line_items[0].line_total == 10
    assert r.line_items[1].line_total == 4 and r.math_reconciled


def test_failed_engine_does_not_change_grand_total(tmp_path):
    path = tmp_path / "r.png"
    path.touch()

    def failed(path):
        raise RuntimeError("unreadable")

    r = normalize_receipt(
        "A",
        ["15", "1.50", "2", "18.50", "GrandTotal", "18.52"],
        ["B-SUBTOTAL", "B-TAX", "B-TIPS", "B-TOTAL", "O", "B-TOTAL"],
        image_path=path,
        ocr_reader=failed,
    )
    assert r.ocr_recheck == "FAILED" and r.total_amount == D("18.52") and r.needs_review


def test_mismatch_on_line_prices():
    r = normalize_receipt(
        "A",
        ["Coffee", "2", "5", "11", "11"],
        ["B-PROD_ITEM", "B-PROD_QUANTITY", "B-PROD_PRICE", "B-PROD_PRICE", "B-TOTAL"],
    )
    assert r.line_items_sum == 11 and not r.math_reconciled and r.needs_review
    assert "LINE_PRICE_MISMATCH" in r.anomaly_flags


def test_store_name_dedup_and_date_year_bounds():
    from datetime import date

    # Case-insensitive span dedup + consecutive-word dedup preserving first-seen casing
    r1 = normalize_receipt(
        "S1",
        ["Applebee's", "APPLEBEE'S", "NEIGHBORHOODGRILL&BAR", "05/10/2074", "10.00"],
        ["B-STORE_NAME", "B-STORE_NAME", "B-STORE_NAME", "B-DATE", "B-TOTAL"],
    )
    assert r1.seller_name == "Applebee's NEIGHBORHOODGRILL&BAR"
    # Future OCR date 2074 rejected cleanly -> MISSING_DATE
    assert r1.invoice_date is None
    assert "MISSING_DATE" in r1.anomaly_flags

    r2 = normalize_receipt(
        "S2",
        ["Walmart", "Walmart", "09/09/89", "10.00"],
        ["B-STORE_NAME", "B-STORE_NAME", "B-DATE", "B-TOTAL"],
    )
    assert r2.seller_name == "Walmart"
    assert r2.invoice_date == date(1989, 9, 9)
    assert "MISSING_DATE" not in r2.anomaly_flags

    # Distinct spans remain joined; vintage 1997 remains valid
    r3 = normalize_receipt(
        "S3",
        ["Berghotel", "GrosseScheidegg", "06/02/97", "54.50"],
        ["B-STORE_NAME", "B-STORE_NAME", "B-DATE", "B-TOTAL"],
    )
    assert r3.seller_name == "Berghotel GrosseScheidegg"
    assert r3.invoice_date == date(1997, 6, 2)

    # Single span containing internal duplicate words also collapses cleanly
    r4 = normalize_receipt(
        "S4",
        ["Walmart", "Walmart", "10.00"],
        ["B-STORE_NAME", "I-STORE_NAME", "B-TOTAL"],
    )
    assert r4.seller_name == "Walmart"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw_dates", "expected_iso"),
    [
        (["2018-03-14", "2018-03-14"], "2018-03-14"),
        (["bad-date", "2019-07-04"], "2019-07-04"),
        (["10/24/14"], "2014-10-24"),
        (["16/02/23"], "2023-02-16"),
        (["29Jan-2017"], "2017-01-29"),
        (["14Jan'18"], "2018-01-14"),
        (["OCT.31'14"], "2014-10-31"),
        (["MONJANUARY11.2016"], "2016-01-11"),
        (["FRI23-10-92"], "1992-10-23"),
        (["08.06.95"], "1995-06-08"),
        (["5/20/2018Sun"], "2018-05-20"),
        (["21-Feb-2016,"], "2016-02-21"),
    ],
)
def test_receipt_date_parsing_formats_and_duplicates(
    raw_dates: list[str], expected_iso: str
) -> None:
    tokens = [*raw_dates, "10.00"]
    tags = [*("B-DATE" for _ in raw_dates), "B-TOTAL"]
    r = normalize_receipt("DATE_FMT", tokens, tags)
    assert r.invoice_date is not None
    assert r.invoice_date.isoformat() == expected_iso
    assert "MISSING_DATE" not in r.anomaly_flags


@pytest.mark.unit
def test_future_bikram_sambat_date_rejected() -> None:
    r = normalize_receipt("BS_FUTURE", ["05/10/2074", "10.00"], ["B-DATE", "B-TOTAL"])
    assert r.invoice_date is None
    assert "MISSING_DATE" in r.anomaly_flags


@pytest.mark.unit
def test_negative_refund_subtotal_gt_total_uses_magnitude() -> None:
    balanced = normalize_receipt(
        "REF_BAL",
        ["SUBTOTAL", "-60.00", "TAX", "-5.70", "TOTAL", "-65.70"],
        ["O", "B-SUBTOTAL", "O", "B-TAX", "O", "B-TOTAL"],
    )
    assert balanced.math_reconciled is True
    assert "SUBTOTAL_GT_TOTAL" not in balanced.anomaly_flags

    unbalanced = normalize_receipt(
        "REF_UNBAL",
        ["SUBTOTAL", "-70.00", "TAX", "-5.00", "TOTAL", "-65.00"],
        ["O", "B-SUBTOTAL", "O", "B-TAX", "O", "B-TOTAL"],
    )
    assert unbalanced.math_reconciled is False
    assert "SUBTOTAL_GT_TOTAL" in unbalanced.anomaly_flags


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tokens", "tags", "expected_currency", "expected_total"),
    [
        (["RM28.00"], ["B-TOTAL"], "MYR", D("28.00")),
        (["EC$13.20"], ["B-TOTAL"], "XCD", D("13.20")),
        (["฿200.00"], ["B-TOTAL"], "THB", D("200.00")),
        (["285000vnd"], ["B-TOTAL"], "VND", D("285000.00")),
        (["Rp", "318.000"], ["O", "B-TOTAL"], None, D("318.000")),
        (["Rp318.000"], ["B-TOTAL"], "IDR", D("318000.00")),
        (["CHF", "54.50"], ["O", "B-TOTAL"], "CHF", D("54.50")),
        (["Total:AED", "44.00"], ["O", "B-TOTAL"], "AED", D("44.00")),
        (["CAD$", "19.99"], ["O", "B-TOTAL"], "CAD", D("19.99")),
        (["S$15.50"], ["B-TOTAL"], "SGD", D("15.50")),
        (["US$", "*114.00"], ["O", "B-TOTAL"], "USD", D("114.00")),
        (["+$9.00"], ["B-TOTAL"], "USD", D("9.00")),
        (["-$9.00"], ["B-TOTAL"], "USD", D("-9.00")),
        (["5.00*"], ["B-TOTAL"], None, D("5.00")),
    ],
)
def test_currency_detection_and_amount_parsing(
    tokens: list[str],
    tags: list[str],
    expected_currency: str | None,
    expected_total: D,
) -> None:
    r = normalize_receipt("CURR", tokens, tags)
    assert r.currency == expected_currency
    assert r.total_amount == expected_total


@pytest.mark.unit
def test_currency_negative_and_precision_edge_cases() -> None:
    assert parse_amount("3.459 USD") == D("3.459")
    assert parse_amount("318.000", currency="IDR") == D("318000.00")
    assert parse_amount("1.234.567") == D("1234567.00")

    # Words containing "rm", "rp", or Target's "RP" label must never trigger false currencies
    for decoy in ("farm", "corp", "RP"):
        r = normalize_receipt("DECOY", [decoy, "12.50"], ["O", "B-TOTAL"])
        assert r.currency is None
        assert r.total_amount == D("12.50")


@pytest.mark.unit
def test_line_item_quantities_and_negative_refund_quantity() -> None:
    r = normalize_receipt(
        "QTY",
        [
            "Coffee",
            "1,00",
            "3.50",
            "Tea",
            "2@",
            "4.00",
            "Steak",
            "-1",
            "-14.99",
            "Water",
            "x3",
            "3.00",
        ],
        [
            "B-PROD_ITEM",
            "B-PROD_QUANTITY",
            "B-PROD_PRICE",
            "B-PROD_ITEM",
            "B-PROD_QUANTITY",
            "B-PROD_PRICE",
            "B-PROD_ITEM",
            "B-PROD_QUANTITY",
            "B-PROD_PRICE",
            "B-PROD_ITEM",
            "B-PROD_QUANTITY",
            "B-PROD_PRICE",
        ],
    )
    assert "INVALID_QUANTITY" not in r.anomaly_flags
    assert [i.quantity for i in r.line_items] == [D("1.00"), D("2"), D("-1"), D("3")]
    assert [i.line_total for i in r.line_items] == [D("3.50"), D("4.00"), D("-14.99"), D("3.00")]


@pytest.mark.unit
def test_best_total_avoids_subtotal_labeled_span() -> None:
    r = normalize_receipt(
        "BEST_TOT",
        ["SUBTOTAL", "293.75", "TAX", "38.19", "TOTAL", "331.94"],
        ["O", "B-TOTAL", "O", "B-TAX", "O", "B-TOTAL"],
    )
    assert r.total_amount == D("331.94")
