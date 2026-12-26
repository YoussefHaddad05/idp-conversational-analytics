"""Unit tests for SQLAlchemy 2.0 PostgreSQL ORM, idempotent repository, and seeding CLI."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

import pandas as pd
import pytest
from sqlalchemy import select

from idp_analytics.storage.normalizer import normalize_receipt, receipt_id
from idp_analytics.storage.postgres.database import get_engine, get_session, init_db
from idp_analytics.storage.postgres.models import (
    ChatMessage,
    ChatSession,
    Document,
    Invoice,
    LineItem,
    ReceiptIngestionLog,
)
from idp_analytics.storage.postgres.repository import (
    get_anomaly_breakdown,
    get_db_summary,
    get_doc_ids,
    get_reconciliation_stats,
    get_top_stores,
    log_ingestion_event,
    upsert_batch,
    upsert_receipt,
)


def _sample_receipt(sample_id: str = "train_0001", *, coffee_price: str = "10.00"):
    tokens = [
        "ACMECAFE",
        "2026-01-15",
        "Coffee",
        "2",
        coffee_price,
        "Subtotal",
        coffee_price,
        "Tax",
        "1.00",
        "Total",
        "11.00",
    ]
    tags = [
        "B-STORE_NAME",
        "B-DATE",
        "B-PROD_ITEM",
        "B-PROD_QUANTITY",
        "B-PROD_PRICE",
        "O",
        "B-SUBTOTAL",
        "O",
        "B-TAX",
        "O",
        "B-TOTAL",
    ]
    return normalize_receipt(
        sample_id,
        tokens,
        tags,
        source="wildreceipt",
        filename=f"{sample_id}.jpg",
        extraction_model="ground_truth",
    )


@pytest.mark.unit
def test_schema_creation_and_upsert_idempotency(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'idp_test.db'}"
    engine = init_db(get_engine(db_url))

    r1 = _sample_receipt("train_0001", coffee_price="10.00")
    r1_updated = normalize_receipt(
        "train_0001",
        ["ACMECAFE", "2026-01-15", "Coffee", "5.00", "Tea", "5.00", "Subtotal", "10.00", "Tax", "1.00", "Total", "11.00"],
        [
            "B-STORE_NAME",
            "B-DATE",
            "B-PROD_ITEM",
            "B-PROD_PRICE",
            "B-PROD_ITEM",
            "B-PROD_PRICE",
            "O",
            "B-SUBTOTAL",
            "O",
            "B-TAX",
            "O",
            "B-TOTAL",
        ],
        source="wildreceipt",
        filename="train_0001.jpg",
        extraction_model="ground_truth",
    )

    with get_session(engine) as session:
        upsert_receipt(session, r1, split="train")

    with get_session(engine) as session:
        # Re-upsert same sample_id with 2 line items instead of 1 -> zero duplicates
        upsert_receipt(session, r1_updated, split="train")

    with get_session(engine) as session:
        summary = get_db_summary(session)
        assert summary["documents"] == 1
        assert summary["invoices"] == 1
        assert summary["line_items"] == 2
        assert summary["splits"] == {"train": 1}

        doc = session.get(Document, UUID(receipt_id("train_0001")))
        assert doc is not None
        assert doc.sample_id == "train_0001"
        assert doc.verification_status == "VERIFIED"
        assert doc.invoice is not None
        assert doc.invoice.math_reconciled is True
        assert sorted(li.description for li in doc.line_items) == ["Coffee", "Tea"]

    engine.dispose()


@pytest.mark.unit
def test_cascade_delete_ingestion_log_and_analytics_queries(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'idp_analytics_test.db'}"
    engine = init_db(get_engine(db_url))

    r1 = _sample_receipt("train_0001")
    r2 = normalize_receipt(
        "val_0002",
        ["BETA_MART", "Juice", "3.00", "Total", "9.00"],
        ["B-STORE_NAME", "B-PROD_ITEM", "B-PROD_PRICE", "O", "B-TOTAL"],
        source="wildreceipt",
        filename="val_0002.jpg",
        extraction_model="layoutlmv3",
    )

    with get_session(engine) as session:
        upsert_batch(session, [(r1, "train"), (r2, "val")])
        log_ingestion_event(
            session,
            doc_id=receipt_id("bad_0003"),
            sample_id="bad_0003",
            batch_id="batch-1",
            token_digest="a" * 64,
            status="PENDING_FIX",
            detail="tokens/tags length mismatch",
        )
        chat = ChatSession(title="Test session")
        session.add(chat)
        session.flush()
        session.add(ChatMessage(session_id=chat.session_id, role="user", content="Total spend?"))

    with get_session(engine) as session:
        assert get_doc_ids(session) == sorted([r1.doc_id, r2.doc_id]) or set(get_doc_ids(session)) == {
            r1.doc_id,
            r2.doc_id,
        }
        assert get_doc_ids(session, verified_only=True) == [r1.doc_id]
        stores = get_top_stores(session, limit=5)
        assert {s["seller_name"] for s in stores} == {"ACMECAFE", "BETA_MART"}

        recon = get_reconciliation_stats(session)
        assert recon["total_docs"] == 2
        assert recon["reconciled"] == 1
        assert recon["mismatched"] == 1
        assert recon["verified"] == 1
        assert recon["needs_review"] == 1

        anomalies = get_anomaly_breakdown(session)
        assert anomalies["MATH_MISMATCH"] == 1

        # Cascade delete removes invoice & line_items for r1
        doc1 = session.get(Document, UUID(r1.doc_id))
        assert doc1 is not None
        session.delete(doc1)

    with get_session(engine) as session:
        summary = get_db_summary(session)
        assert summary["documents"] == 1
        assert summary["invoices"] == 1
        assert summary["line_items"] == 1
        assert summary["receipt_ingestion_log"] == 1
        assert summary["chat_sessions"] == 1
        assert summary["chat_messages"] == 1
        remaining_logs = session.scalars(select(ReceiptIngestionLog)).all()
        assert len(remaining_logs) == 1 and remaining_logs[0].status == "PENDING_FIX"
        assert session.get(Invoice, UUID(r1.doc_id)) is None
        assert session.scalars(select(LineItem).where(LineItem.doc_id == UUID(r1.doc_id))).all() == []

    engine.dispose()


@pytest.mark.unit
def test_seed_local_db_smoke_sqlite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.seed_local_db as seed_cli

    train_pq = tmp_path / "train.parquet"
    val_pq = tmp_path / "val.parquet"

    pd.DataFrame(
        [
            {
                "sample_id": "train_0001",
                "image_path": "img/1.jpg",
                "tokens": ["SHOP_A", "Tea", "5.00", "Total", "5.00"],
                "bboxes": [[0, 0, 50, 10], [0, 20, 40, 30], [60, 20, 90, 30], [0, 40, 40, 50], [60, 40, 90, 50]],
                "bio_tags": ["B-STORE_NAME", "B-PROD_ITEM", "B-PROD_PRICE", "O", "B-TOTAL"],
            },
            {
                "sample_id": "train_0002",
                "image_path": "img/2.jpg",
                "tokens": ["SHOP_B", "Cake", "4.00", "Total", "4.00"],
                "bboxes": [[0, 0, 50, 10], [0, 20, 40, 30], [60, 20, 90, 30], [0, 40, 40, 50], [60, 40, 90, 50]],
                "bio_tags": ["B-STORE_NAME", "B-PROD_ITEM", "B-PROD_PRICE", "O", "B-TOTAL"],
            },
        ]
    ).to_parquet(train_pq, index=False)

    pd.DataFrame(
        [
            {
                "sample_id": "val_0003",
                "image_path": "img/3.jpg",
                "tokens": ["SHOP_C", "Bad", "Tag"],
                "bboxes": [[0, 0, 10, 10]],  # intentional alignment mismatch -> logged PENDING_FIX
                "bio_tags": ["B-STORE_NAME", "O", "O"],
            }
        ]
    ).to_parquet(val_pq, index=False)

    monkeypatch.setattr(
        seed_cli,
        "_split_parquet_path",
        lambda split_name: train_pq if split_name == "train" else val_pq,
    )

    db_url = f"sqlite:///{tmp_path / 'seeded.db'}"
    report = seed_cli.seed_database(
        splits=["train", "val"],
        source="ground_truth",
        database_url=db_url,
    )
    assert report["seeded"] == 2
    assert report["skipped"] == 1
    assert report["summary"]["documents"] == 2
    assert report["summary"]["line_items"] == 2
    assert report["summary"]["receipt_ingestion_log"] == 1
