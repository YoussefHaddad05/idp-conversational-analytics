"""Ground-truth EDA audit and visual bbox/BIO overlay generator for WildReceipt."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from idp_analytics.config import DatasetConfig, load_dataset_config, resolve_path
from idp_analytics.data.bio_converter import validate_bio_sequence

logger = logging.getLogger(__name__)

_OVERLAY_PALETTE = [
    "#E63946",
    "#1D3557",
    "#2A9D8F",
    "#E76F51",
    "#6A4C93",
    "#264653",
    "#D62828",
    "#0077B6",
    "#588157",
    "#9B2226",
    "#3A86FF",
    "#8338EC",
]


def _split_stats(df: pd.DataFrame, entity_types: Sequence[str]) -> dict[str, Any]:
    lengths = df["num_tokens"].to_numpy(dtype=np.int64)
    span_counts: Counter[str] = Counter()
    doc_counts: Counter[str] = Counter()
    invalid_bio = 0
    invalid_bboxes = 0
    length_mismatch = 0

    for row in df.itertuples(index=False):
        tokens = list(row.tokens)
        bboxes = list(row.bboxes)
        bio_tags = list(row.bio_tags)
        label_ids = list(row.label_ids)
        if not (len(tokens) == len(bboxes) == len(bio_tags) == len(label_ids)):
            length_mismatch += 1
        if validate_bio_sequence(bio_tags):
            invalid_bio += 1
        for box in bboxes:
            x0, y0, x1, y1 = (int(c) for c in box)
            if not (0 <= x0 <= x1 <= 1000 and 0 <= y0 <= y1 <= 1000):
                invalid_bboxes += 1

        seen_in_doc: set[str] = set()
        for tag in bio_tags:
            tag_s = str(tag)
            if tag_s.startswith("B-"):
                ent = tag_s[2:]
                span_counts[ent] += 1
                seen_in_doc.add(ent)
        for ent in seen_in_doc:
            doc_counts[ent] += 1

    return {
        "num_docs": int(len(df)),
        "total_tokens": int(lengths.sum()) if len(lengths) else 0,
        "token_length_stats": {
            "min": int(lengths.min()) if len(lengths) else 0,
            "mean": round(float(lengths.mean()), 2) if len(lengths) else 0.0,
            "p50": int(np.percentile(lengths, 50)) if len(lengths) else 0,
            "p90": int(np.percentile(lengths, 90)) if len(lengths) else 0,
            "p95": int(np.percentile(lengths, 95)) if len(lengths) else 0,
            "p99": int(np.percentile(lengths, 99)) if len(lengths) else 0,
            "max": int(lengths.max()) if len(lengths) else 0,
            "docs_over_512": int((lengths > 512).sum()) if len(lengths) else 0,
        },
        "invalid_bio_docs": invalid_bio,
        "invalid_bboxes": invalid_bboxes,
        "length_mismatches": length_mismatch,
        "entity_spans": {ent: int(span_counts[ent]) for ent in entity_types},
        "entity_docs": {ent: int(doc_counts[ent]) for ent in entity_types},
    }


def run_wildreceipt_audit(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    labels_cfg: Mapping[str, Any],
    splits_data: Mapping[str, Any],
    *,
    dataset_config: DatasetConfig | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audit processed WildReceipt splits for schema validity, overlaps, lengths, and support."""
    cfg = dataset_config or load_dataset_config()
    entity_types = [str(e) for e in labels_cfg["entity_types"]]

    tr_ids = set(df_train["sample_id"].astype(str))
    va_ids = set(df_val["sample_id"].astype(str))
    te_ids = set(df_test["sample_id"].astype(str))

    splits_summary = {
        "train": _split_stats(df_train, entity_types),
        "val": _split_stats(df_val, entity_types),
        "test": _split_stats(df_test, entity_types),
    }

    report: dict[str, Any] = {
        "dataset": cfg.dataset.name,
        "archive_url": cfg.dataset.archive_url,
        "label_schema": {
            "num_labels": int(labels_cfg["num_labels"]),
            "entity_types": entity_types,
            "o_tag": str(labels_cfg["o_tag"]),
            "values_only": True,
        },
        "split_protocol": splits_data.get("protocol", "wildreceipt_official"),
        "split_counts": {
            "train": len(df_train),
            "val": len(df_val),
            "test": len(df_test),
            "total": len(df_train) + len(df_val) + len(df_test),
        },
        "overlap_audit": {
            "train_val_overlap": len(tr_ids & va_ids),
            "train_test_overlap": len(tr_ids & te_ids),
            "val_test_overlap": len(va_ids & te_ids),
        },
        "splits": splits_summary,
        "max_tokens_overall": max(
            s["token_length_stats"]["max"] for s in splits_summary.values()
        ),
        "total_invalid_bio_docs": sum(s["invalid_bio_docs"] for s in splits_summary.values()),
        "total_invalid_bboxes": sum(s["invalid_bboxes"] for s in splits_summary.values()),
    }

    target = output_path if output_path is not None else cfg.outputs.audit_path
    resolved = resolve_path(target)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Saved WildReceipt EDA audit report to %s", resolved)
    return report


def generate_audit_overlays(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    raw_dir: str | Path = "data/raw/wildreceipt",
    overlays_dir: str | Path = "reports/figures/audit_overlays",
    entity_types: Sequence[str] = (),
) -> list[Path]:
    """Render annotated bounding-box & BIO overlay PNGs for visual inspection."""
    resolved_raw = resolve_path(raw_dir)
    resolved_out = resolve_path(overlays_dir)
    resolved_out.mkdir(parents=True, exist_ok=True)

    # Clear stale overlays (e.g. from FATURA2) before regenerating
    for old_png in resolved_out.glob("*.png"):
        old_png.unlink()

    color_map = {
        ent: _OVERLAY_PALETTE[idx % len(_OVERLAY_PALETTE)]
        for idx, ent in enumerate(entity_types)
    }

    # Select representative samples: TIPS receipts + general receipts from train/val/test
    selected: list[tuple[str, pd.Series]] = []
    for split_name, df, target_n in (("train", df_train, 3), ("val", df_val, 2), ("test", df_test, 3)):
        tips_rows = [
            row for _, row in df.iterrows() if any(str(t) == "B-TIPS" for t in row["bio_tags"])
        ]
        other_rows = [
            row for _, row in df.iterrows() if not any(str(t) == "B-TIPS" for t in row["bio_tags"])
        ]
        chosen = tips_rows[:1] + other_rows[: max(0, target_n - (1 if tips_rows else 0))]
        for row in chosen[:target_n]:
            selected.append((split_name, row))

    saved_paths: list[Path] = []
    for split_name, row in selected:
        img_path = resolved_raw / str(row["image_path"])
        with Image.open(img_path) as im:
            canvas = im.convert("RGB")
        w, h = canvas.size
        draw = ImageDraw.Draw(canvas)

        seen_boxes: set[tuple[int, int, int, int, str]] = set()
        for box, tag in zip(row["bboxes"], row["bio_tags"], strict=True):
            tag_s = str(tag)
            ent = tag_s[2:] if tag_s.startswith(("B-", "I-")) else "O"
            key = (int(box[0]), int(box[1]), int(box[2]), int(box[3]), ent)
            if key in seen_boxes:
                continue
            seen_boxes.add(key)

            x0 = int(round(box[0] * w / 1000.0))
            y0 = int(round(box[1] * h / 1000.0))
            x1 = int(round(box[2] * w / 1000.0))
            y1 = int(round(box[3] * h / 1000.0))
            color = "#888888" if ent == "O" else color_map.get(ent, "#FF0000")
            width_px = 1 if ent == "O" else 3
            draw.rectangle([x0, y0, x1, y1], outline=color, width=width_px)
            if ent != "O":
                draw.text((x0 + 2, max(0, y0 - 11)), ent, fill=color)

        out_path = resolved_out / f"{split_name}_{row['sample_id']}.png"
        canvas.save(out_path)
        saved_paths.append(out_path)

    logger.info("Saved %d WildReceipt audit overlay PNGs to %s", len(saved_paths), resolved_out)
    return saved_paths
