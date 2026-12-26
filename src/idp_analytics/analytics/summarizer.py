"""Grounded natural-language summarizer over SQL, ChartSpec, and RAG evidence."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any

from idp_analytics.analytics.llm_client import LLMClient
from idp_analytics.analytics.rag import RAGResult, format_rag_context
from idp_analytics.analytics.router import format_history_for_prompt
from idp_analytics.analytics.text_to_sql import SQLQueryResult
from idp_analytics.schemas import ChartSpec, ChatMessageOut

logger = logging.getLogger(__name__)

_SUMMARIZER_SYSTEM_PROMPT = """You are DocuMind AI, an executive financial receipt analytics assistant.
Synthesize a clear, concise, 100% evidence-grounded answer from the provided PostgreSQL SQL results and/or retrieved ChromaDB receipt chunks.

Strict Grounding Rules:
1. Quote ONLY exact figures, store names, dates, flags, and doc_ids present in the provided SQL rows or RAG context. Never invent or extrapolate numbers.
2. Currency Safety: WildReceipt contains mixed currencies (including high-value IDR/VND receipts whose `currency` column is NULL). NEVER blindly prepend `$` unless currency is explicitly known to be USD. When summarizing multi-store aggregates or large amounts without explicit currency tags, state amounts cleanly without `$` and briefly note that currencies may be mixed/unspecified.
3. Truncation Notice: If `sql_truncated` is true, explicitly mention that the returned SQL table was capped at `row_count` rows.
4. Empty Evidence: If `sql_row_count == 0` and no RAG chunks are retrieved, state clearly that no matching receipts were found.
5. Citations: When retrieved RAG chunks or `doc_id`s are present, cite supporting receipts cleanly using `[Source N]` and/or `doc_id`."""


def _deterministic_fallback_summary(
    *,
    sql_result: SQLQueryResult | None,
    rag_result: RAGResult | None,
) -> str:
    parts: list[str] = []
    if sql_result is not None:
        if sql_result.error:
            parts.append(f"SQL query could not be completed: {sql_result.error}")
        elif sql_result.row_count == 0:
            parts.append("No matching receipts were found in PostgreSQL.")
        elif sql_result.row_count == 1:
            kv = ", ".join(f"{k}={v}" for k, v in sql_result.rows[0].items())
            parts.append(f"Query returned 1 result: {kv}.")
        else:
            preview = "; ".join(
                ", ".join(f"{k}={v}" for k, v in row.items())
                for row in sql_result.rows[:5]
            )
            trunc_note = " (results truncated)" if sql_result.truncated else ""
            parts.append(
                f"Query returned {sql_result.row_count} rows{trunc_note}. Top rows: {preview}."
            )

    if rag_result is not None and rag_result.chunks:
        cited = ", ".join(
            f"[Source {idx} | doc_id={chunk.doc_id}]"
            for idx, chunk in enumerate(rag_result.chunks[:5], start=1)
        )
        parts.append(f"Matched {len(rag_result.chunks)} receipt context chunk(s): {cited}.")

    if not parts:
        return "No matching receipts were found for your query."
    return " ".join(parts)


class ResponseSummarizer:
    """Synthesize grounded answers across analytical SQL rows and semantic RAG chunks."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client

    def summarize(
        self,
        *,
        question: str,
        intent: str,
        sql_result: SQLQueryResult | None = None,
        chart_spec: ChartSpec | None = None,
        rag_result: RAGResult | None = None,
        history: Sequence[ChatMessageOut] | None = None,
    ) -> str:
        """Produce a grounded natural-language summary, with deterministic fallback on LLM error."""
        has_sql_rows = sql_result is not None and sql_result.row_count > 0
        has_rag_chunks = rag_result is not None and bool(rag_result.chunks)

        # Short-circuit cleanly when both structured and semantic tracks returned empty without error
        if (
            not has_sql_rows
            and not has_rag_chunks
            and (sql_result is None or not sql_result.error)
        ):
            return "No matching receipts were found for your query."

        if self.llm_client is None:
            return _deterministic_fallback_summary(sql_result=sql_result, rag_result=rag_result)

        blocks: list[str] = [f"User Question: {question}", f"Routed Intent: {intent}"]
        history_block = format_history_for_prompt(history, limit=4)
        if history_block:
            blocks.append(f"Recent History:\n{history_block}")

        if sql_result is not None:
            sql_payload: dict[str, Any] = {
                "sql": sql_result.sql,
                "row_count": sql_result.row_count,
                "sql_truncated": sql_result.truncated,
                "error": sql_result.error,
                "rows_sample": sql_result.rows[:25],
            }
            blocks.append("PostgreSQL Results:\n" + json.dumps(sql_payload, indent=2, default=str))

        if chart_spec is not None:
            blocks.append(
                f"Chart Spec: chart_type={chart_spec.chart_type}, "
                f"x_column={chart_spec.x_column}, y_columns={chart_spec.y_columns}"
            )

        if rag_result is not None and rag_result.chunks:
            rag_ctx = rag_result.context or format_rag_context(rag_result.chunks)
            blocks.append(f"Retrieved Receipt Context:\n{rag_ctx}")

        try:
            answer = self.llm_client.generate_text(
                "\n\n".join(blocks),
                system_prompt=_SUMMARIZER_SYSTEM_PROMPT,
                temperature=0.0,
            ).strip()
            if answer:
                return answer
        except Exception as exc:
            logger.warning(
                "ResponseSummarizer LLM call failed (%s: %s); returning deterministic summary.",
                type(exc).__name__,
                exc,
            )

        return _deterministic_fallback_summary(sql_result=sql_result, rag_result=rag_result)
