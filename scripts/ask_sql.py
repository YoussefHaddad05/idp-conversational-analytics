"""CLI to run validated read-only analytics SQL or natural-language Text-to-SQL.

Usage:
    python scripts/ask_sql.py --sql "SELECT seller_name, COUNT(*) AS cnt FROM invoices GROUP BY seller_name ORDER BY cnt DESC LIMIT 10"
    python scripts/ask_sql.py --question "Top 10 stores by total spend"
"""

from __future__ import annotations

import argparse
import json
import logging

from idp_analytics.analytics.charts import build_chart_spec
from idp_analytics.analytics.llm_client import (
    LLMResponseFormatError,
    MissingAPIKeyError,
    create_llm_client,
)
from idp_analytics.analytics.text_to_sql import SQLValidationError, TextToSQLEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sql", help="Execute a validated read-only PostgreSQL SELECT query.")
    group.add_argument("--question", help="Generate and run SQL from a natural-language question.")
    parser.add_argument(
        "--chart-type",
        default=None,
        choices=["bar", "line", "area", "pie", "scatter", "table"],
        help="Optional preferred chart type override.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max LLM self-correction retries for --question.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

    if args.sql:
        engine = TextToSQLEngine()
        try:
            result = engine.execute_sql(args.sql, question=args.sql)
        except SQLValidationError as exc:
            raise SystemExit(f"SQL validation blocked: {exc}") from exc
        question = args.sql
    else:
        try:
            llm_client = create_llm_client()
            engine = TextToSQLEngine(llm_client=llm_client)
            result = engine.ask(args.question, max_retries=args.max_retries)
            used_provider = getattr(llm_client, "last_used_provider", None) or llm_client.provider
            used_model = getattr(llm_client, "last_used_model", None) or llm_client.model
            logging.info("Answered using %s/%s", used_provider, used_model)
        except (MissingAPIKeyError, LLMResponseFormatError, RuntimeError) as exc:
            raise SystemExit(str(exc)) from exc
        question = args.question

    chart = build_chart_spec(question, result, preferred_type=args.chart_type)
    payload = {
        "sql": result.sql,
        "attempts": result.attempts,
        "execution_ms": result.execution_ms,
        "row_count": result.row_count,
        "truncated": result.truncated,
        "doc_ids": result.doc_ids[:20],
        "error": result.error,
        "rows": result.rows[:25],
        "chart_spec": chart.model_dump() if chart is not None else None,
    }
    print(json.dumps(payload, indent=2))
    if result.error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
