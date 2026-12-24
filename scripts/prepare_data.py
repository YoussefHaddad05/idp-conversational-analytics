"""End-to-end data preparation CLI for WildReceipt (25-tag values-only IOB2).

Pipeline:
1. Download / verify official OpenMMLab WildReceipt archive in data/raw/wildreceipt/.
2. Build frozen 25-label Option A values-only IOB2 schema in configs/labels.json.
3. Generate stratified 80/20 train/val split + untouched official test split (seed=42)
   saved to data/processed/splits_wildreceipt.json.
4. Collapse 8-point polygon quads to [x0, y0, x1, y1], sort at the box level into
   deterministic reading order, expand multi-word boxes with box-boundary B-/I- tags,
   and assert zero invalid IOB2 transitions.
5. Save lightweight Parquet splits to data/processed/{train,val,test,wildreceipt_all}.parquet.
6. Run full EDA audit (reports/wildreceipt_eda_audit.json) + visual overlay PNGs.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from idp_analytics.config import load_base_config, load_dataset_config, resolve_path
from idp_analytics.data.audit import generate_audit_overlays, run_wildreceipt_audit
from idp_analytics.data.bio_converter import (
    build_label_vocab,
    expand_boxes_to_word_bio,
    save_labels_json,
    validate_bio_sequence,
)
from idp_analytics.data.download import load_wildreceipt_dataset
from idp_analytics.data.reading_order import sort_reading_order
from idp_analytics.data.splitter import build_wildreceipt_splits, save_splits_json

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare official WildReceipt dataset for 6-model sequence benchmarking."
    )
    parser.add_argument(
        "--dataset-config",
        default="configs/dataset.yaml",
        help="Path to dataset configuration YAML.",
    )
    parser.add_argument(
        "--base-config",
        default="configs/base.yaml",
        help="Path to base configuration YAML.",
    )
    parser.add_argument(
        "--skip-audit",
        action="store_true",
        help="Skip writing reports/wildreceipt_eda_audit.json and overlay PNGs.",
    )
    return parser.parse_args()


def _save_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(resolved, index=False)
    return resolved


def main() -> None:
    args = parse_args()
    base_cfg = load_base_config(args.base_config)
    ds_cfg = load_dataset_config(args.dataset_config)

    logging.basicConfig(
        level=getattr(logging, base_cfg.logging.level.upper(), logging.INFO),
        format=base_cfg.logging.format,
    )

    prep = ds_cfg.preprocessing
    vocab = build_label_vocab(
        raw_tag_to_entity=prep.raw_tag_to_entity,
        placeholder_tag_ids=prep.drop_tag_ids,
        o_tag=prep.o_tag,
    )
    labels_path = save_labels_json(vocab, ds_cfg.outputs.labels_path)
    label2id: dict[str, int] = vocab["label2id"]
    logger.info("Froze %d BIO labels to %s", vocab["num_labels"], labels_path)

    raw_dataset = load_wildreceipt_dataset(ds_cfg)
    raw_records: list[dict[str, Any]] = raw_dataset["train"] + raw_dataset["test"]

    splits_data = build_wildreceipt_splits(
        raw_records,
        val_ratio=ds_cfg.splits.val_ratio,
        seed=ds_cfg.splits.seed,
        stratify_entities=ds_cfg.splits.stratify_entities,
        raw_tag_to_entity=prep.raw_tag_to_entity,
    )
    splits_path = save_splits_json(splits_data, ds_cfg.splits.splits_path)
    logger.info("Saved WildReceipt splits to %s (%s)", splits_path, splits_data["counts"])

    processed_rows: list[dict[str, Any]] = []
    for rec in raw_records:
        # Sort at the box level FIRST (using coordinates only), then expand words per box.
        sorted_boxes = sort_reading_order(
            tokens=rec["box_texts"],
            bboxes=rec["box_bboxes"],
            ner_tags=rec["box_labels"],
            line_y_tolerance=prep.reading_order.line_y_tolerance,
            bbox_scale=prep.bbox_scale,
            image_size=(rec["width"], rec["height"]),
            already_normalized=(prep.raw_bbox_space != "pixel"),
        )
        assert sorted_boxes.ner_tags is not None
        tokens, bboxes, bio_tags = expand_boxes_to_word_bio(
            box_texts=sorted_boxes.tokens,
            box_bboxes=sorted_boxes.bboxes,
            box_labels=sorted_boxes.ner_tags,
            raw_tag_to_entity=prep.raw_tag_to_entity,
            o_tag=prep.o_tag,
        )
        invalid = validate_bio_sequence(bio_tags, o_tag=prep.o_tag)
        if invalid:
            raise ValueError(
                f"Invalid IOB2 sequence in {rec['sample_id']} at indices {invalid}"
            )
        label_ids = [label2id[tag] for tag in bio_tags]

        processed_rows.append(
            {
                "sample_id": rec["sample_id"],
                "image_path": rec["image_path"],
                "width": rec["width"],
                "height": rec["height"],
                "tokens": tokens,
                "bboxes": bboxes,
                "bio_tags": bio_tags,
                "label_ids": label_ids,
                "num_tokens": len(tokens),
            }
        )

    df_all = pd.DataFrame(processed_rows)
    _save_parquet(df_all, ds_cfg.outputs.processed_all)

    train_ids = set(splits_data["train"])
    val_ids = set(splits_data["val"])
    test_ids = set(splits_data["test"])

    df_train = df_all[df_all["sample_id"].isin(train_ids)].reset_index(drop=True)
    df_val = df_all[df_all["sample_id"].isin(val_ids)].reset_index(drop=True)
    df_test = df_all[df_all["sample_id"].isin(test_ids)].reset_index(drop=True)

    _save_parquet(df_train, ds_cfg.outputs.processed_train)
    _save_parquet(df_val, ds_cfg.outputs.processed_val)
    _save_parquet(df_test, ds_cfg.outputs.processed_test)
    logger.info(
        "Saved processed Parquets: train=%d, val=%d, test=%d",
        len(df_train),
        len(df_val),
        len(df_test),
    )

    if not args.skip_audit:
        run_wildreceipt_audit(
            df_train=df_train,
            df_val=df_val,
            df_test=df_test,
            labels_cfg=vocab,
            splits_data=splits_data,
            dataset_config=ds_cfg,
        )
        generate_audit_overlays(
            df_train=df_train,
            df_val=df_val,
            df_test=df_test,
            raw_dir=ds_cfg.dataset.raw_dir,
            entity_types=vocab["entity_types"],
        )


if __name__ == "__main__":
    main()
