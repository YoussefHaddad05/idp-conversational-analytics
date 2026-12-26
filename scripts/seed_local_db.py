"""Seed normalized WildReceipt documents into PostgreSQL idempotently.

Usage:
    python scripts/seed_local_db.py --smoke
    python scripts/seed_local_db.py --splits train val test --source ground_truth
    python scripts/seed_local_db.py --splits val --source predictions --model layoutlmv3 --predictions data/processed/layoutlmv3_val_predictions.json
"""

from __future__ import annotations

import argparse
import json
import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from idp_analytics.config import load_dataset_config, resolve_path
from idp_analytics.storage.normalizer import normalize_receipt, receipt_id
from idp_analytics.storage.postgres.database import get_engine, get_session, init_db
from idp_analytics.storage.postgres.ingestion_log import (
    RecurringAlignmentError,
    normalize_for_batch,
    token_digest,
)
from idp_analytics.storage.postgres.repository import (
    get_anomaly_breakdown,
    get_db_summary,
    get_reconciliation_stats,
    get_top_stores,
    log_ingestion_event,
    upsert_receipt,
)
from idp_analytics.storage.receipt_spans import AlignmentError

logger = logging.getLogger(__name__)


def _split_parquet_path(split_name: str) -> Path:
    ds_cfg = load_dataset_config()
    mapping = {
        "train": ds_cfg.outputs.processed_train,
        "val": ds_cfg.outputs.processed_val,
        "test": ds_cfg.outputs.processed_test,
    }
    if split_name not in mapping:
        raise ValueError(f"Unsupported split {split_name!r}; expected train, val, or test.")
    return resolve_path(mapping[split_name])


def _load_split_records(split_name: str, limit: int | None = None) -> list[dict[str, Any]]:
    path = _split_parquet_path(split_name)
    df = pd.read_parquet(path)
    if limit is not None:
        df = df.iloc[:limit]
    return df.to_dict("records")


def _resolve_bio_tags(
    records: list[dict[str, Any]],
    *,
    source: str,
    predictions: dict[str, list[str]] | None,
) -> list[list[str]]:
    if source == "ground_truth":
        return [[str(tag) for tag in rec["bio_tags"]] for rec in records]
    if predictions is None:
        raise ValueError("--predictions JSON file is required when --source predictions.")
    out: list[list[str]] = []
    for rec in records:
        sid = str(rec["sample_id"])
        if sid not in predictions:
            raise KeyError(f"Missing prediction entry for sample_id={sid!r}")
        out.append([str(tag) for tag in predictions[sid]])
    return out


def seed_database(
    *,
    splits: list[str] | tuple[str, ...] = ("train", "val", "test"),
    source: str = "ground_truth",
    model_name: str | None = None,
    predictions_path: Path | None = None,
    database_url: str | None = None,
    limit: int | None = None,
    use_ocr: bool = False,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Normalize WildReceipt splits and seed PostgreSQL idempotently."""
    ds_cfg = load_dataset_config()
    raw_dir = resolve_path(ds_cfg.dataset.raw_dir)
    predictions_map: dict[str, list[str]] | None = None
    if predictions_path is not None:
        predictions_map = json.loads(resolve_path(predictions_path).read_text(encoding="utf-8"))

    eff_model = model_name or ("ground_truth" if source == "ground_truth" else "layoutlmv3")
    run_batch_id = batch_id or f"seed-{uuid4().hex[:12]}"

    engine = init_db(get_engine(database_url))
    is_postgres = engine.dialect.name == "postgresql"

    log_conn_cm: Any = nullcontext(None)
    if is_postgres:
        import psycopg

        pg_dsn = engine.url.render_as_string(hide_password=False).replace(
            "postgresql+psycopg://", "postgresql://"
        )
        log_conn_cm = psycopg.connect(pg_dsn, autocommit=True)

    seeded = 0
    skipped = 0
    remaining = limit

    try:
        with log_conn_cm as log_conn, get_session(engine) as session:
            for split_name in splits:
                if remaining is not None and remaining <= 0:
                    break
                records = _load_split_records(split_name, limit=remaining)
                if remaining is not None:
                    remaining -= len(records)

                tags_list = _resolve_bio_tags(
                    records,
                    source=source,
                    predictions=predictions_map,
                )
                for rec, bio_tags in zip(records, tags_list, strict=True):
                    sample_id = str(rec["sample_id"])
                    tokens = [str(t) for t in rec["tokens"]]
                    bboxes = [[int(c) for c in box] for box in rec["bboxes"]]
                    img_path = (
                        raw_dir / str(rec["image_path"])
                        if (use_ocr and rec.get("image_path"))
                        else None
                    )

                    if is_postgres and log_conn is not None:
                        try:
                            receipt = normalize_for_batch(
                                log_conn,
                                run_batch_id,
                                sample_id,
                                tokens,
                                bio_tags,
                                bboxes=bboxes,
                                image_path=img_path,
                                source="wildreceipt",
                                filename=str(rec.get("image_path") or sample_id),
                                extraction_model=eff_model,
                            )
                        except RecurringAlignmentError as exc:
                            logger.error("Recurring alignment failure on %s: %s", sample_id, exc)
                            skipped += 1
                            continue
                    else:
                        try:
                            receipt = normalize_receipt(
                                sample_id,
                                tokens,
                                bio_tags,
                                bboxes=bboxes,
                                image_path=img_path,
                                source="wildreceipt",
                                filename=str(rec.get("image_path") or sample_id),
                                extraction_model=eff_model,
                            )
                        except AlignmentError as exc:
                            log_ingestion_event(
                                session,
                                doc_id=receipt_id(sample_id),
                                sample_id=sample_id,
                                batch_id=run_batch_id,
                                token_digest=token_digest(tokens),
                                status="PENDING_FIX",
                                detail=str(exc),
                            )
                            skipped += 1
                            continue

                    if receipt is None:
                        skipped += 1
                        continue

                    upsert_receipt(
                        session,
                        receipt,
                        split=split_name,
                        source_model=eff_model,
                    )
                    seeded += 1

        with get_session(engine) as read_session:
            summary = get_db_summary(read_session)
            reconcil = get_reconciliation_stats(read_session)
            anomalies = get_anomaly_breakdown(read_session)
            top_stores = get_top_stores(read_session, limit=5)

        return {
            "batch_id": run_batch_id,
            "source": source,
            "model": eff_model,
            "splits": list(splits),
            "seeded": seeded,
            "skipped": skipped,
            "summary": summary,
            "reconciliation": reconcil,
            "anomalies": anomalies,
            "top_stores": top_stores,
        }
    finally:
        engine.dispose()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="Processed splits to seed into PostgreSQL.",
    )
    parser.add_argument(
        "--source",
        choices=["ground_truth", "predictions"],
        default="ground_truth",
        help="Use parquet gold BIO tags or model predictions JSON.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name recorded in extraction_model / source_model (e.g., layoutlmv3).",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="JSON mapping sample_id -> BIO tags when --source predictions.",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Override DATABASE_URL from .env.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max total receipts to seed.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a quick 25-document smoke seed (unless --limit is explicitly set).",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Enable PaddleOCR image fallback on arithmetic mismatches.",
    )
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        help="Skip PaddleOCR fallback (default fast offline mode).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    eff_limit = args.limit if args.limit is not None else (25 if args.smoke else None)
    eff_source = args.source
    if args.predictions is not None and eff_source == "ground_truth":
        eff_source = "predictions"

    report = seed_database(
        splits=args.splits,
        source=eff_source,
        model_name=args.model,
        predictions_path=args.predictions,
        database_url=args.database_url,
        limit=eff_limit,
        use_ocr=bool(args.ocr and not args.skip_ocr),
    )
    summary = report["summary"]
    recon = report["reconciliation"]
    n_docs = max(1, summary["documents"])
    avg_items = summary["line_items"] / float(n_docs)

    print("\n=== PostgreSQL Seeding & Reconciliation Report ===")
    print(f"Batch ID         : {report['batch_id']}")
    print(f"Source / Model   : {report['source']} / {report['model']}")
    print(f"Seeded / Skipped : {report['seeded']} / {report['skipped']}")
    print(
        f"DB Counts        : documents={summary['documents']}, invoices={summary['invoices']}, "
        f"line_items={summary['line_items']} (avg {avg_items:.2f}/doc), "
        f"log_events={summary['receipt_ingestion_log']}"
    )
    print(f"Split Breakdown  : {summary['splits']}")
    print(
        f"Reconciliation   : reconciled={recon['reconciled']}, mismatched={recon['mismatched']}, "
        f"uncheckable={recon['uncheckable']} | needs_review={recon['needs_review']} | "
        f"verified={recon['verified']}"
    )
    top_flags = dict(list(report["anomalies"].items())[:10])
    print(f"Top Anomaly Flags: {top_flags}")
    print(f"Top 5 Stores     : {report['top_stores']}")


if __name__ == "__main__":
    main()
