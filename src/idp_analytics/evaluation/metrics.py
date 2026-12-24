"""Strict entity-level BIO evaluation metrics and benchmark aggregation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from idp_analytics.config import resolve_path
from idp_analytics.data.bio_converter import load_labels_json

_AGGREGATE_KEYS = {"micro avg", "macro avg", "weighted avg", "samples avg"}


def _get_entity_types() -> list[str] | None:
    try:
        labels_path = resolve_path("configs/labels.json")
        if labels_path.exists():
            data = load_labels_json(labels_path)
            ents = data.get("entity_types")
            if isinstance(ents, list):
                return [str(e) for e in ents]
    except Exception:
        return None
    return None


def evaluate_bio_predictions(
    true_tags: Sequence[Sequence[str]],
    pred_tags: Sequence[Sequence[str]],
    *,
    model_name: str,
    split_name: str,
    split_mode: str = "official",
    latencies_ms: Sequence[float] | None = None,
    param_count: int | None = None,
    checkpoint_size_mb: float | None = None,
    entity_types: Sequence[str] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute strict seqeval BIO metrics and operational stats across documents.

    Args:
        true_tags: Ground-truth BIO tag sequences (`list[list[str]]`).
        pred_tags: Predicted BIO tag sequences (`list[list[str]]`).
        model_name: Model identifier (e.g., `bilstm_crf`, `hmm`, `layoutlmv3`).
        split_name: Evaluated split (`val` or `test`).
        split_mode: Split protocol (default `official`).
        latencies_ms: Optional per-document inference times in milliseconds.
        param_count: Optional model parameter count.
        checkpoint_size_mb: Optional serialized checkpoint size in megabytes.
        entity_types: Optional explicit entity list (used to flag 0-support classes).
        extra_metadata: Optional extra key/values stored in `metadata`.

    Returns:
        JSON-serializable metrics dictionary.
    """
    if len(true_tags) != len(pred_tags):
        raise ValueError(
            f"Document count mismatch: true={len(true_tags)} vs pred={len(pred_tags)}"
        )
    if len(true_tags) == 0:
        raise ValueError("Cannot evaluate empty true_tags / pred_tags.")

    true_list: list[list[str]] = []
    pred_list: list[list[str]] = []
    for idx, (t_seq, p_seq) in enumerate(zip(true_tags, pred_tags, strict=True)):
        if len(t_seq) != len(p_seq):
            raise ValueError(
                f"Token length mismatch at doc {idx}: true={len(t_seq)} vs pred={len(p_seq)}"
            )
        true_list.append([str(t) for t in t_seq])
        pred_list.append([str(p) for p in p_seq])

    report_dict = classification_report(
        true_list,
        pred_list,
        mode="strict",
        scheme=IOB2,
        zero_division=0,
        output_dict=True,
    )

    micro_p = float(
        precision_score(
            true_list, pred_list, mode="strict", scheme=IOB2, average="micro", zero_division=0
        )
    )
    micro_r = float(
        recall_score(
            true_list, pred_list, mode="strict", scheme=IOB2, average="micro", zero_division=0
        )
    )
    micro_f1 = float(
        f1_score(
            true_list, pred_list, mode="strict", scheme=IOB2, average="micro", zero_division=0
        )
    )

    discovered = [k for k in report_dict if k not in _AGGREGATE_KEYS]
    if entity_types is not None:
        all_entities = list(dict.fromkeys([*entity_types, *discovered]))
    else:
        configured_entities = _get_entity_types()
        if configured_entities and discovered and set(discovered).issubset(set(configured_entities)):
            all_entities = configured_entities
        else:
            all_entities = discovered

    per_entity: dict[str, dict[str, float | int]] = {}
    for ent in all_entities:
        if ent in report_dict:
            vals = report_dict[ent]
            per_entity[ent] = {
                "precision": round(float(vals["precision"]), 6),
                "recall": round(float(vals["recall"]), 6),
                "f1": round(float(vals["f1-score"]), 6),
                "support": int(vals["support"]),
            }
        else:
            per_entity[ent] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "support": 0,
            }

    zero_support_entities = [ent for ent, vals in per_entity.items() if vals["support"] == 0]
    supported_f1s = [float(vals["f1"]) for vals in per_entity.values() if vals["support"] > 0]
    all_f1s = [float(vals["f1"]) for vals in per_entity.values()]

    macro_f1 = float(np.mean(all_f1s)) if all_f1s else 0.0
    support_filtered_macro_f1 = float(np.mean(supported_f1s)) if supported_f1s else 0.0

    exact_matches = sum(
        1 for t_seq, p_seq in zip(true_list, pred_list, strict=True) if t_seq == p_seq
    )
    exact_match_doc_accuracy = float(exact_matches / len(true_list))

    avg_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    if latencies_ms is not None and len(latencies_ms) > 0:
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        avg_latency_ms = round(float(np.mean(lat_arr)), 4)
        p95_latency_ms = round(float(np.percentile(lat_arr, 95)), 4)

    return {
        "model_name": model_name,
        "split_name": split_name,
        "split_mode": split_mode,
        "num_docs": len(true_list),
        "micro_precision": round(micro_p, 6),
        "micro_recall": round(micro_r, 6),
        "micro_f1": round(micro_f1, 6),
        "macro_f1": round(macro_f1, 6),
        "support_filtered_macro_f1": round(support_filtered_macro_f1, 6),
        "zero_support_entities": zero_support_entities,
        "exact_match_doc_accuracy": round(exact_match_doc_accuracy, 6),
        "avg_latency_ms": avg_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "param_count": int(param_count) if param_count is not None else None,
        "checkpoint_size_mb": round(float(checkpoint_size_mb), 4)
        if checkpoint_size_mb is not None
        else None,
        "per_entity": per_entity,
        "metadata": dict(extra_metadata) if extra_metadata else {},
    }


def save_metrics_report(report: Mapping[str, Any], output_path: str | Path) -> Path:
    """Save a model evaluation report JSON to disk."""
    resolved = resolve_path(output_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as fh:
        json.dump(dict(report), fh, indent=2)
    return resolved


def build_benchmark_summary(
    metrics_dir: str | Path = "reports/metrics",
    out_csv: str | Path = "reports/benchmark_summary.csv",
    out_json: str | Path = "reports/benchmark_summary.json",
) -> pd.DataFrame:
    """Aggregate all per-model metric JSON files into unified CSV and JSON comparison tables."""
    resolved_dir = resolve_path(metrics_dir)
    rows: list[dict[str, Any]] = []

    if resolved_dir.exists():
        for json_file in sorted(resolved_dir.glob("*.json")):
            with json_file.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            rows.append(
                {
                    "model_name": data.get("model_name"),
                    "split_name": data.get("split_name"),
                    "split_mode": data.get("split_mode"),
                    "num_docs": data.get("num_docs"),
                    "micro_precision": data.get("micro_precision"),
                    "micro_recall": data.get("micro_recall"),
                    "micro_f1": data.get("micro_f1"),
                    "macro_f1": data.get("macro_f1"),
                    "support_filtered_macro_f1": data.get("support_filtered_macro_f1"),
                    "exact_match_doc_accuracy": data.get("exact_match_doc_accuracy"),
                    "avg_latency_ms": data.get("avg_latency_ms"),
                    "p95_latency_ms": data.get("p95_latency_ms"),
                    "param_count": data.get("param_count"),
                    "checkpoint_size_mb": data.get("checkpoint_size_mb"),
                    "zero_support_entities": ", ".join(data.get("zero_support_entities", [])),
                }
            )

    columns = [
        "model_name",
        "split_name",
        "split_mode",
        "num_docs",
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_f1",
        "support_filtered_macro_f1",
        "exact_match_doc_accuracy",
        "avg_latency_ms",
        "p95_latency_ms",
        "param_count",
        "checkpoint_size_mb",
        "zero_support_entities",
    ]
    df = pd.DataFrame(rows, columns=columns)
    if not df.empty:
        df = df.sort_values(
            by=["split_mode", "support_filtered_macro_f1", "micro_f1"],
            ascending=[True, False, False],
        ).reset_index(drop=True)

    resolved_csv = resolve_path(out_csv)
    resolved_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(resolved_csv, index=False)

    resolved_json = resolve_path(out_json)
    resolved_json.parent.mkdir(parents=True, exist_ok=True)
    with resolved_json.open("w", encoding="utf-8") as fh:
        json.dump(df.to_dict(orient="records"), fh, indent=2)

    return df
