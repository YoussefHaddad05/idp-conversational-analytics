"""6-model NLP benchmark report endpoint reading tracked JSON/CSV metrics reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from idp_analytics.config import resolve_path
from idp_analytics.schemas import BenchmarkModelOut, BenchmarksResponse

router = APIRouter(prefix="/api/benchmarks", tags=["benchmarks"])


def _parse_zero_support(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(item) for item in raw if str(item).strip()]
    if isinstance(raw, str) and raw.strip():
        return [part.strip() for part in raw.split(",") if part.strip()]
    return []


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _to_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(float(val))


def load_benchmarks_payload(reports_dir: str | Path = "reports") -> BenchmarksResponse:
    """Load `benchmark_summary.{json,csv}` enriched with `metrics/*_official.json`."""
    base_dir = resolve_path(reports_dir)
    summary_json = base_dir / "benchmark_summary.json"
    summary_csv = base_dir / "benchmark_summary.csv"
    metrics_dir = base_dir / "metrics"

    rows: list[dict[str, Any]] = []
    if summary_json.is_file():
        rows = list(json.loads(summary_json.read_text(encoding="utf-8")))
    elif summary_csv.is_file():
        with summary_csv.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))

    models: list[BenchmarkModelOut] = []
    for row in rows:
        name = str(row["model_name"])
        split_mode = str(row.get("split_mode") or "official")
        per_entity: dict[str, dict[str, Any]] = {}
        detail_path = metrics_dir / f"{name}_{split_mode}.json"
        if detail_path.is_file():
            detail = json.loads(detail_path.read_text(encoding="utf-8"))
            per_entity = dict(detail.get("per_entity") or {})

        models.append(
            BenchmarkModelOut(
                model_name=name,
                split_name=str(row.get("split_name") or "test"),
                split_mode=split_mode,
                num_docs=_to_int(row.get("num_docs")) or 0,
                micro_precision=_to_float(row.get("micro_precision")) or 0.0,
                micro_recall=_to_float(row.get("micro_recall")) or 0.0,
                micro_f1=_to_float(row.get("micro_f1")) or 0.0,
                macro_f1=_to_float(row.get("macro_f1")) or 0.0,
                support_filtered_macro_f1=_to_float(row.get("support_filtered_macro_f1")) or 0.0,
                exact_match_doc_accuracy=_to_float(row.get("exact_match_doc_accuracy")) or 0.0,
                avg_latency_ms=_to_float(row.get("avg_latency_ms")),
                p95_latency_ms=_to_float(row.get("p95_latency_ms")),
                param_count=_to_int(row.get("param_count")),
                checkpoint_size_mb=_to_float(row.get("checkpoint_size_mb")),
                zero_support_entities=_parse_zero_support(row.get("zero_support_entities")),
                per_entity=per_entity,
            )
        )

    return BenchmarksResponse(models=models)


@router.get("", response_model=BenchmarksResponse)
def get_benchmarks() -> BenchmarksResponse:
    """Return WildReceipt official split comparison metrics for all evaluated models."""
    return load_benchmarks_payload()
