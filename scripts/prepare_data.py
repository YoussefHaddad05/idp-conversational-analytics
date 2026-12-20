"""End-to-end Phase 1 data preparation CLI for mathieu1256/FATURA2-invoices.

Pipeline:
1. Download / load cached FATURA2-invoices dataset from Hugging Face.
2. Run and save the ground-truth EDA audit report (unless --skip-audit).
3. Recover canonical template IDs (T00..T49) and collision-free sample IDs.
4. Normalize pixel bounding boxes to [0, 1000] integer coordinates.
5. Filter structural placeholder tokens ("table", "logo") and empty tokens.
6. Sort (tokens, bboxes, ner_tags) into deterministic reading order.
7. Convert tags to strict BIO labels and freeze configs/labels.json.
8. Generate splits_intra.json and splits_inter.json.
9. Save lightweight Parquet files (without raw PIL images) to data/processed/.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from idp_analytics.config import load_base_config, load_dataset_config, resolve_path
from idp_analytics.data.audit import run_fatura2_audit
from idp_analytics.data.bio_converter import (
    build_label_vocab,
    convert_tags_to_bio,
    filter_placeholder_tokens,
    save_labels_json,
)
from idp_analytics.data.download import load_fatura2_dataset
from idp_analytics.data.reading_order import sort_reading_order
from idp_analytics.data.splitter import (
    assign_template_ids,
    build_inter_splits,
    build_intra_splits,
    save_splits_json,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare FATURA2-invoices for 5-model benchmarking.")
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
        help="Skip rewriting reports/fatura2_eda_audit.json.",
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

    ds = load_fatura2_dataset(ds_cfg)

    if not args.skip_audit:
        logger.info("Running ground-truth EDA audit...")
        run_fatura2_audit(ds=ds, dataset_config=ds_cfg)

    # 1. Build frozen BIO label vocabulary
    prep = ds_cfg.preprocessing
    vocab = build_label_vocab(
        raw_tag_to_entity=prep.raw_tag_to_entity,
        placeholder_tag_ids=prep.placeholder_tag_ids,
        o_tag=prep.o_tag,
    )
    labels_path = save_labels_json(vocab, ds_cfg.outputs.labels_path)
    label2id: dict[str, int] = vocab["label2id"]
    logger.info("Froze %d BIO labels to %s", vocab["num_labels"], labels_path)

    # 2. Collect raw records across HF train + test, reading actual image (width, height) dynamically
    raw_records: list[dict[str, Any]] = []
    for hf_split in (ds_cfg.dataset.hf_train_split, ds_cfg.dataset.hf_test_split):
        split_ds = ds[hf_split]
        for hf_index, row in enumerate(split_ds):
            img = row.get("image")
            if img is not None and hasattr(img, "size"):
                img_w, img_h = int(img.size[0]), int(img.size[1])
            else:
                img_w, img_h = prep.default_image_width, prep.default_image_height
            raw_records.append(
                {
                    "sample_id": f"{hf_split}_{row['id']}",
                    "hf_split": hf_split,
                    "hf_index": hf_index,
                    "hf_id": str(row["id"]),
                    "tokens": row["tokens"],
                    "bboxes": row["bboxes"],
                    "ner_tags": row["ner_tags"],
                    "image_width": img_w,
                    "image_height": img_h,
                }
            )

    # 3. Assign canonical template IDs (T00..T49) across all 10,000 samples
    template_ids = assign_template_ids(raw_records)
    for rec, tpl_id in zip(raw_records, template_ids, strict=True):
        rec["template_id"] = tpl_id

    # 4. Generate & persist canonical intra and inter splits
    intra_splits = build_intra_splits(
        raw_records,
        train_size=ds_cfg.splits.train_size,
        val_size=ds_cfg.splits.val_size,
        test_size=ds_cfg.splits.test_size,
        seed=ds_cfg.splits.seed,
    )
    inter_splits = build_inter_splits(
        raw_records,
        val_templates_count=ds_cfg.splits.inter_val_templates,
        test_templates_count=ds_cfg.splits.inter_test_templates,
        seed=ds_cfg.splits.seed,
        preserve_hf_test=True,
    )
    intra_path = save_splits_json(intra_splits, ds_cfg.splits.intra_path)
    inter_path = save_splits_json(inter_splits, ds_cfg.splits.inter_path)
    logger.info(
        "Saved splits -> intra: %s (%s) | inter: %s (%s)",
        intra_path,
        intra_splits["counts"],
        inter_path,
        inter_splits["counts"],
    )

    # 5. Process every document: placeholder filtering -> bbox norm & reading sort -> BIO tags
    processed_rows: list[dict[str, Any]] = []
    for rec in raw_records:
        tokens = rec["tokens"]
        bboxes = rec["bboxes"]
        ner_tags = rec["ner_tags"]

        if prep.filter_placeholders:
            tokens, bboxes, ner_tags = filter_placeholder_tokens(
                tokens=tokens,
                bboxes=bboxes,
                ner_tags=ner_tags,
                placeholder_tokens=prep.placeholder_tokens,
                placeholder_tag_ids=prep.placeholder_tag_ids,
            )

        sorted_doc = sort_reading_order(
            tokens=tokens,
            bboxes=bboxes,
            ner_tags=ner_tags,
            line_y_tolerance=prep.reading_order.line_y_tolerance,
            bbox_scale=prep.bbox_scale,
            image_size=(rec["image_width"], rec["image_height"]),
            already_normalized=(prep.raw_bbox_space != "pixel"),
        )
        assert sorted_doc.ner_tags is not None
        bio_tags = convert_tags_to_bio(
            ner_tags=sorted_doc.ner_tags,
            raw_tag_to_entity=prep.raw_tag_to_entity,
            o_tag=prep.o_tag,
        )
        label_ids = [label2id[tag] for tag in bio_tags]

        processed_rows.append(
            {
                "sample_id": rec["sample_id"],
                "hf_split": rec["hf_split"],
                "hf_index": rec["hf_index"],
                "hf_id": rec["hf_id"],
                "template_id": rec["template_id"],
                "image_width": rec["image_width"],
                "image_height": rec["image_height"],
                "tokens": sorted_doc.tokens,
                "bboxes": sorted_doc.bboxes,
                "bio_tags": bio_tags,
                "label_ids": label_ids,
                "num_tokens": len(sorted_doc.tokens),
            }
        )

    df_all = pd.DataFrame(processed_rows)
    all_path = _save_parquet(df_all, ds_cfg.outputs.processed_all)
    logger.info("Saved %d processed records to %s", len(df_all), all_path)

    # Save canonical inter-template train/val/test parquet views for fast model loading
    inter_sets = {
        "train": set(inter_splits["train"]),
        "val": set(inter_splits["val"]),
        "test": set(inter_splits["test"]),
    }
    _save_parquet(
        df_all[df_all["sample_id"].isin(inter_sets["train"])].reset_index(drop=True),
        ds_cfg.outputs.processed_train,
    )
    _save_parquet(
        df_all[df_all["sample_id"].isin(inter_sets["val"])].reset_index(drop=True),
        ds_cfg.outputs.processed_val,
    )
    _save_parquet(
        df_all[df_all["sample_id"].isin(inter_sets["test"])].reset_index(drop=True),
        ds_cfg.outputs.processed_test,
    )
    logger.info(
        "Saved split Parquet files: train=%d, val=%d, test=%d",
        len(inter_sets["train"]),
        len(inter_sets["val"]),
        len(inter_sets["test"]),
    )


if __name__ == "__main__":
    main()
