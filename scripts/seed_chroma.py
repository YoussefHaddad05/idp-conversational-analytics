"""Seed normalized WildReceipt documents into ChromaDB with deterministic PostgreSQL UUID5 doc_ids.

Usage:
    python scripts/seed_chroma.py --verify-postgres
    python scripts/seed_chroma.py --splits train val test --mode persistent --reset
    python scripts/seed_chroma.py --mode http --batch-size 64
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from idp_analytics.config import get_settings, load_dataset_config, resolve_path
from idp_analytics.storage.chroma.store import ChromaVectorStore
from idp_analytics.storage.normalizer import NormalizedReceipt, normalize_receipt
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


def _load_normalized_records(
    splits: list[str] | tuple[str, ...],
    *,
    limit: int | None = None,
) -> tuple[list[NormalizedReceipt], int]:
    records: list[NormalizedReceipt] = []
    skipped = 0
    remaining = limit

    for split_name in splits:
        if remaining is not None and remaining <= 0:
            break
        df = pd.read_parquet(_split_parquet_path(split_name))
        if remaining is not None:
            df = df.iloc[:remaining]
            remaining -= len(df)

        for rec in df.to_dict("records"):
            sample_id = str(rec["sample_id"])
            tokens = [str(t) for t in rec["tokens"]]
            bboxes = [[int(c) for c in box] for box in rec["bboxes"]]
            bio_tags = [str(t) for t in rec["bio_tags"]]
            try:
                normalized = normalize_receipt(
                    sample_id,
                    tokens,
                    bio_tags,
                    bboxes=bboxes,
                    source="wildreceipt",
                    filename=str(rec.get("image_path") or sample_id),
                    extraction_model="ground_truth",
                )
                records.append(normalized)
            except AlignmentError as exc:
                logger.warning("Skipping %s due to alignment error: %s", sample_id, exc)
                skipped += 1
    return records, skipped


def _distinct_chroma_doc_ids(store: ChromaVectorStore) -> set[str]:
    result = store.collection.get(include=["metadatas"])
    metadatas = list(result.get("metadatas") or [])
    ids = list(result.get("ids") or [])
    doc_ids: set[str] = set()
    for chunk_id, meta in zip(ids, metadatas, strict=False):
        if isinstance(meta, dict) and meta.get("doc_id"):
            doc_ids.add(str(meta["doc_id"]))
        elif chunk_id:
            doc_ids.add(str(chunk_id).split(":", 1)[0])
    return doc_ids


def _verify_postgres_parity(chroma_doc_ids: set[str]) -> dict[str, int]:
    from sqlalchemy import text

    from idp_analytics.storage.postgres.database import get_readonly_engine

    engine = get_readonly_engine()
    try:
        with engine.connect() as conn:
            pg_ids = {
                str(row[0])
                for row in conn.execute(text("SELECT doc_id::text FROM documents")).fetchall()
            }
    finally:
        engine.dispose()

    missing_in_chroma = len(pg_ids - chroma_doc_ids)
    extra_in_chroma = len(chroma_doc_ids - pg_ids)
    return {
        "postgres_docs": len(pg_ids),
        "chroma_docs": len(chroma_doc_ids),
        "matched_docs": len(pg_ids & chroma_doc_ids),
        "missing_in_chroma": missing_in_chroma,
        "extra_in_chroma": extra_in_chroma,
    }


def seed_chroma(
    *,
    splits: list[str] | tuple[str, ...] = ("train", "val", "test"),
    mode: str = "persistent",
    batch_size: int = 64,
    reset: bool = False,
    limit: int | None = None,
    verify_postgres: bool = False,
) -> dict[str, Any]:
    """Normalize WildReceipt splits and index them into ChromaDB."""
    settings = get_settings()
    store = ChromaVectorStore.from_settings(settings, mode=mode)  # type: ignore[arg-type]
    if reset:
        logger.info("Resetting ChromaDB collection '%s' before indexing.", store.collection_name)
        store.client.delete_collection(store.collection_name)
        store = ChromaVectorStore.from_settings(settings, mode=mode)  # type: ignore[arg-type]

    records, skipped = _load_normalized_records(splits, limit=limit)
    chunk_ids = store.index_documents(records, batch_size=batch_size)
    chroma_doc_ids = _distinct_chroma_doc_ids(store)

    report: dict[str, Any] = {
        "mode": mode,
        "collection": store.collection_name,
        "records_processed": len(records),
        "skipped": skipped,
        "indexed_chunks_written": len(chunk_ids),
        "total_collection_chunks": store.count(),
        "distinct_doc_ids": len(chroma_doc_ids),
    }
    if verify_postgres:
        report["postgres_parity"] = _verify_postgres_parity(chroma_doc_ids)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="Processed WildReceipt splits to index into ChromaDB.",
    )
    parser.add_argument(
        "--mode",
        choices=["persistent", "http"],
        default="persistent",
        help="ChromaDB client mode (local persistent directory or HTTP service).",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding upsert batch size.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the ChromaDB collection before indexing.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max receipts to index.")
    parser.add_argument(
        "--verify-postgres",
        action="store_true",
        help="Verify exact doc_id parity against PostgreSQL documents table.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    report = seed_chroma(
        splits=args.splits,
        mode=args.mode,
        batch_size=args.batch_size,
        reset=args.reset,
        limit=args.limit,
        verify_postgres=args.verify_postgres,
    )
    print("\n=== ChromaDB Seeding Report ===")
    print(f"Mode / Collection : {report['mode']} / {report['collection']}")
    print(f"Records / Skipped : {report['records_processed']} / {report['skipped']}")
    print(f"Total Chunks      : {report['total_collection_chunks']}")
    print(f"Distinct doc_ids  : {report['distinct_doc_ids']}")
    if "postgres_parity" in report:
        parity = report["postgres_parity"]
        print(
            f"Postgres Parity   : matched={parity['matched_docs']}/{parity['postgres_docs']} "
            f"(missing_in_chroma={parity['missing_in_chroma']}, "
            f"extra_in_chroma={parity['extra_in_chroma']})"
        )
        if parity["missing_in_chroma"] > 0:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
