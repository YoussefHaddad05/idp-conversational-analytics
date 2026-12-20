"""Ground-truth EDA audit for mathieu1256/FATURA2-invoices.

Inspects Hugging Face features, bbox coordinate ranges, template signatures,
ner_tag distributions, placeholder tokens, sequence length percentiles,
reading-order monotonicity, and train/test template overlap before freezing
preprocessing contracts.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from datasets import DatasetDict

from idp_analytics.config import DatasetConfig, load_dataset_config, resolve_path
from idp_analytics.data.download import get_dataset_features_summary, load_fatura2_dataset
from idp_analytics.data.splitter import compute_template_signature

logger = logging.getLogger(__name__)


def _bbox_is_reading_order(
    bboxes: list[list[float | int]],
    y_tol: float = 12.0,
) -> tuple[bool, int]:
    """Check if a sequence of [x0, y0, x1, y1] boxes follows top-to-bottom, left-to-right order."""
    if len(bboxes) <= 1:
        return True, 0
    inversions = 0
    for idx in range(len(bboxes) - 1):
        ax0, ay0, _, ay1 = bboxes[idx]
        bx0, by0, _, by1 = bboxes[idx + 1]
        ay_center = 0.5 * (ay0 + ay1)
        by_center = 0.5 * (by0 + by1)
        if by_center < ay_center - y_tol or (
            abs(by_center - ay_center) <= y_tol and bx0 < ax0 - 2
        ):
            inversions += 1
    return inversions == 0, inversions


def _tags_look_class_grouped(ner_tags: list[int], o_tag_id: int = 13) -> bool:
    """Heuristic: check if non-O entity tags appear as single contiguous blocks per tag."""
    seen_finished: set[int] = set()
    prev = None
    for tag in ner_tags:
        if tag != prev:
            if prev is not None and prev != o_tag_id:
                seen_finished.add(prev)
            if tag != o_tag_id and tag in seen_finished:
                return False
            prev = tag
    return len(seen_finished) > 1


def run_fatura2_audit(
    ds: DatasetDict | None = None,
    dataset_config: DatasetConfig | None = None,
    output_path: str | Path | None = None,
    sample_reading_order_n: int = 100,
) -> dict[str, Any]:
    """Run a comprehensive ground-truth audit on FATURA2-invoices and save JSON report."""
    cfg = dataset_config or load_dataset_config()
    dataset = ds if ds is not None else load_fatura2_dataset(cfg)
    features_summary = get_dataset_features_summary(dataset)
    raw_tag_map = cfg.preprocessing.raw_tag_to_entity
    o_tag_id = cfg.preprocessing.o_tag_id

    # Collect all template signatures globally so T00..T49 match splitter.py
    all_sigs: set[tuple[Any, ...]] = set()
    split_sigs: dict[str, list[tuple[Any, ...]]] = {}
    for split_name in dataset:
        split_meta = dataset[split_name].select_columns(["bboxes", "ner_tags"])
        sigs = [
            compute_template_signature(r["bboxes"], r["ner_tags"])
            for r in split_meta
        ]
        split_sigs[split_name] = sigs
        all_sigs.update(sigs)
    sig_to_template_id = {sig: f"T{idx:02d}" for idx, sig in enumerate(sorted(all_sigs))}

    split_reports: dict[str, Any] = {}
    templates_by_split: dict[str, set[str]] = {}

    for split_name in dataset:
        split_full = dataset[split_name]
        cols = [c for c in ("id", "tokens", "bboxes", "ner_tags") if c in split_full.column_names]
        split_meta = split_full.select_columns(cols)
        template_ids = [sig_to_template_id[s] for s in split_sigs[split_name]]
        template_counts = Counter(template_ids)
        templates_by_split[split_name] = set(template_counts.keys())

        ids: list[str] = []
        lengths: list[int] = []
        tag_counts: Counter[int] = Counter()
        placeholder_counts: Counter[str] = Counter()
        placeholder_tags: dict[str, Counter[str]] = defaultdict(Counter)
        sample_tokens_per_tag: dict[str, list[str]] = defaultdict(list)

        bbox_mins = [float("inf")] * 4
        bbox_maxs = [float("-inf")] * 4
        invalid_bboxes = 0

        for row in split_meta:
            sample_id = str(row["id"])
            tokens: list[str] = row["tokens"]
            bboxes: list[list[float | int]] = row["bboxes"]
            ner_tags: list[int] = row["ner_tags"]

            ids.append(sample_id)
            lengths.append(len(tokens))

            for tok, box, tag_id in zip(tokens, bboxes, ner_tags, strict=False):
                tid = int(tag_id)
                tag_counts[tid] += 1
                tag_label = raw_tag_map.get(tid, str(tid))

                stripped = tok.strip()
                lower = stripped.lower()
                if stripped == "":
                    placeholder_counts["<EMPTY_OR_WHITESPACE>"] += 1
                    placeholder_tags["<EMPTY_OR_WHITESPACE>"][tag_label] += 1
                elif lower in {"table", "logo", "[table]", "[logo]", "<table>", "<logo>"}:
                    placeholder_counts[lower] += 1
                    placeholder_tags[lower][tag_label] += 1

                if (
                    len(sample_tokens_per_tag[tag_label]) < 12
                    and stripped
                    and stripped not in sample_tokens_per_tag[tag_label]
                ):
                    sample_tokens_per_tag[tag_label].append(stripped)

                if len(box) == 4:
                    for i in range(4):
                        val = float(box[i])
                        bbox_mins[i] = min(bbox_mins[i], val)
                        bbox_maxs[i] = max(bbox_maxs[i], val)
                    if box[0] > box[2] or box[1] > box[3]:
                        invalid_bboxes += 1

        # Sample image dimensions
        image_sizes: list[list[int]] = []
        if "image" in split_full.column_names:
            for idx in range(min(25, len(split_full))):
                img = split_full[idx]["image"]
                if hasattr(img, "size"):
                    image_sizes.append([int(img.size[0]), int(img.size[1])])

        # Sample invoices across distinct templates for reading-order check
        sampled_indices: list[int] = []
        seen_tpls: set[str] = set()
        for idx, tpl in enumerate(template_ids):
            if tpl not in seen_tpls:
                sampled_indices.append(idx)
                seen_tpls.add(tpl)
            if len(sampled_indices) >= sample_reading_order_n:
                break
        if len(sampled_indices) < min(sample_reading_order_n, len(split_meta)):
            for idx in range(len(split_meta)):
                if idx not in sampled_indices:
                    sampled_indices.append(idx)
                if len(sampled_indices) >= min(sample_reading_order_n, len(split_meta)):
                    break

        ordered_count = 0
        total_inversions = 0
        class_grouped_count = 0
        reading_order_examples: list[dict[str, Any]] = []

        bbox_y_span = (bbox_maxs[3] - bbox_mins[1]) if bbox_maxs[3] > bbox_mins[1] else 1000.0
        y_tol = 0.012 * bbox_y_span

        for idx in sampled_indices:
            row = split_meta[idx]
            is_ordered, inv = _bbox_is_reading_order(row["bboxes"], y_tol=y_tol)
            if is_ordered:
                ordered_count += 1
            total_inversions += inv
            if _tags_look_class_grouped(row["ner_tags"], o_tag_id=o_tag_id):
                class_grouped_count += 1
            if not is_ordered and len(reading_order_examples) < 5:
                reading_order_examples.append(
                    {
                        "id": str(row["id"]),
                        "template_id": template_ids[idx],
                        "num_tokens": len(row["tokens"]),
                        "inversions": inv,
                        "first_10_tokens": row["tokens"][:10],
                        "first_10_bboxes": row["bboxes"][:10],
                        "first_10_tags": row["ner_tags"][:10],
                    }
                )

        len_arr = np.asarray(lengths, dtype=np.int64)
        freq_table = []
        for tag_id, count in sorted(tag_counts.items(), key=lambda x: x[0]):
            label = raw_tag_map.get(tag_id, str(tag_id))
            freq_table.append(
                {
                    "tag_id": tag_id,
                    "label": label,
                    "count": int(count),
                    "sample_tokens": sample_tokens_per_tag.get(label, [])[:8],
                }
            )

        split_reports[split_name] = {
            "num_rows": len(split_meta),
            "sample_ids": ids[:10],
            "num_unique_templates": len(template_counts),
            "template_count_min_max": [
                min(template_counts.values()) if template_counts else 0,
                max(template_counts.values()) if template_counts else 0,
            ],
            "template_counts": dict(sorted(template_counts.items())),
            "bbox_coordinate_range": {
                "min_x0_y0_x1_y1": [None if v == float("inf") else v for v in bbox_mins],
                "max_x0_y0_x1_y1": [None if v == float("-inf") else v for v in bbox_maxs],
                "invalid_min_gt_max_count": invalid_bboxes,
                "sample_image_wh": image_sizes[:5],
            },
            "sequence_length_stats": {
                "min": int(len_arr.min()) if len(len_arr) else 0,
                "mean": round(float(len_arr.mean()), 2) if len(len_arr) else 0.0,
                "p50": int(np.percentile(len_arr, 50)) if len(len_arr) else 0,
                "p90": int(np.percentile(len_arr, 90)) if len(len_arr) else 0,
                "p95": int(np.percentile(len_arr, 95)) if len(len_arr) else 0,
                "p99": int(np.percentile(len_arr, 99)) if len(len_arr) else 0,
                "max": int(len_arr.max()) if len(len_arr) else 0,
                "pct_over_512": round(float((len_arr > 512).mean() * 100.0), 2)
                if len(len_arr)
                else 0.0,
            },
            "ner_tag_frequencies": freq_table,
            "placeholder_tokens": {
                "counts": dict(placeholder_counts),
                "tag_breakdown": {k: dict(v) for k, v in placeholder_tags.items()},
            },
            "reading_order_check": {
                "sampled_invoices": len(sampled_indices),
                "already_in_reading_order_count": ordered_count,
                "out_of_order_count": len(sampled_indices) - ordered_count,
                "total_inversions": total_inversions,
                "avg_inversions_per_doc": round(total_inversions / max(1, len(sampled_indices)), 2),
                "class_grouped_heuristic_count": class_grouped_count,
                "examples_out_of_order": reading_order_examples,
            },
        }

    train_tpls = templates_by_split.get("train", set())
    test_tpls = templates_by_split.get("test", set())
    overlap = sorted(train_tpls & test_tpls)

    audit_report = {
        "features_schema": features_summary,
        "raw_tag_to_entity": {str(k): v for k, v in sorted(raw_tag_map.items())},
        "splits": split_reports,
        "template_overlap_audit": {
            "total_unique_templates": len(sig_to_template_id),
            "train_unique_templates": len(train_tpls),
            "test_unique_templates": len(test_tpls),
            "overlap_count": len(overlap),
            "train_only_templates": sorted(train_tpls - test_tpls),
            "test_only_templates": sorted(test_tpls - train_tpls),
            "overlapping_templates": overlap,
        },
    }

    target_path = output_path if output_path is not None else cfg.outputs.audit_path
    resolved_out = resolve_path(target_path)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    with resolved_out.open("w", encoding="utf-8") as fh:
        json.dump(audit_report, fh, indent=2)

    logger.info("Saved FATURA2 EDA audit report to %s", resolved_out)
    return audit_report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_fatura2_audit()
