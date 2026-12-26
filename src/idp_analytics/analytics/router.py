"""3-way conversational analytics intent router (analytical | semantic | hybrid)."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from idp_analytics.analytics.llm_client import LLMClient, MissingAPIKeyError
from idp_analytics.schemas import ChatMessageOut, QueryRouteResult

logger = logging.getLogger(__name__)

_HYBRID_SQL_RE = re.compile(
    r"\b(top\s+\d+|highest|lowest|largest|biggest|most\s+common|reconcil|"
    r"missing_total|math_mismatch|failed\s+math|anomal|discrepanc|need[s]?\s+review|"
    r"over\s+\$?\d+|under\s+\$?\d+|between\b)\b",
    re.I,
)
_SEMANTIC_TEXT_RE = re.compile(
    r"\b(explain|why|what\s+went\s+wrong|summarize|summary|describe|detail|"
    r"mention(?:ing|ed)?|comment|note|address|appear\s+on|what\s+items\s+were)\b",
    re.I,
)
_ANALYTICAL_RE = re.compile(
    r"\b(how\s+many|count|total|sum|average|avg|mean|max|min|top\s+\d+|"
    r"percentage|percent|ratio|breakdown|trend|monthly|yearly|bucket|group)\b",
    re.I,
)

_ROUTER_SYSTEM_PROMPT = """You are the 3-way intent router for DocuMind AI receipt/invoice analytics.
Classify the user's question into exactly ONE intent:

1. "analytical": Structured aggregations, totals, averages, counts, top-N store/item rankings, time trends, spend buckets, anomaly/reconciliation breakdowns, percentage splits, or exact numeric/table lookups solved by PostgreSQL SQL alone.
2. "semantic": Qualitative or textual receipt search, fuzzy item/merchant context lookup ("find receipts mentioning...", "describe what was bought at..."), addresses/notes, or single-receipt narrative questions best answered via ChromaDB RAG.
3. "hybrid": Requires BOTH structured SQL filtering/ranking (PostgreSQL) AND textual receipt inspection/explanation (ChromaDB RAG filtered by SQL `doc_ids`) — e.g., "Find the top 3 receipts with the largest reconciliation_diff and explain what items and anomalies appear on them", or "Show Shell Canada receipts with MISSING_TOTAL and summarize what was purchased".

Routing guidelines:
- Route exact/literal merchant names, specific product/SKU strings, or receipt-token searches (e.g., "Shell Canada", "air miles", "arctic bulk", "train_1131") to "hybrid" so PostgreSQL `ILIKE` (with `%` wildcards between words) finds matching `doc_id`s first and RAG inspects the receipt text.
- Keep broad conceptual or thematic queries (e.g., "coffee shops or cafes", "alcoholic drinks like beer, wine, or cocktails", "breakfast meals") on "semantic" unless structured SQL ranking/aggregation is also requested.
- Set `requires_chart=true` when the user asks for rankings, trends, distributions, comparisons, or breakdowns (usually false for single scalars or pure semantic summaries).
- For "hybrid", ALWAYS set `sql_subquery_hint` to explicitly include `d.doc_id` in the SQL SELECT list so retrieved rows can filter ChromaDB RAG, and set `semantic_subquery_hint` for what to extract/explain from those receipts.
- Use recent conversation history (if provided) to resolve follow-up pronouns ("those", "which of them", "that store", "the first one").
- Return ONLY a JSON object with ALL of these exact keys:
  {"intent": "analytical" | "semantic" | "hybrid", "confidence": 0.0-1.0, "reasoning": "<short reason>", "requires_chart": true | false, "sql_subquery_hint": "<hint or null>", "semantic_subquery_hint": "<hint or null>"}"""


def format_history_for_prompt(history: Sequence[ChatMessageOut] | None, *, limit: int = 6) -> str:
    """Render recent conversation turns into compact prompt context."""
    if not history:
        return ""
    lines: list[str] = []
    for msg in list(history)[-limit:]:
        meta_parts: list[str] = []
        if msg.routed_intent:
            meta_parts.append(f"intent={msg.routed_intent}")
        if msg.retrieved_doc_ids:
            meta_parts.append(f"doc_ids={msg.retrieved_doc_ids[:5]}")
        tag = f" ({', '.join(meta_parts)})" if meta_parts else ""
        snippet = " ".join(msg.content.split())[:300]
        lines.append(f"{msg.role.capitalize()}{tag}: {snippet}")
    return "\n".join(lines)


def _heuristic_route(question: str, *, reason: str) -> QueryRouteResult:
    has_hybrid_sql = bool(_HYBRID_SQL_RE.search(question))
    has_semantic = bool(_SEMANTIC_TEXT_RE.search(question))
    has_analytical = bool(_ANALYTICAL_RE.search(question))

    if has_hybrid_sql and has_semantic:
        return QueryRouteResult(
            intent="hybrid",
            confidence=0.65,
            reasoning=f"Heuristic hybrid fallback ({reason}).",
            requires_chart=False,
            sql_subquery_hint=f"Filter/rank matching receipts and ALWAYS select d.doc_id: {question}",
            semantic_subquery_hint=question,
        )
    if has_semantic and not has_analytical:
        return QueryRouteResult(
            intent="semantic",
            confidence=0.65,
            reasoning=f"Heuristic semantic fallback ({reason}).",
            requires_chart=False,
            semantic_subquery_hint=question,
        )
    return QueryRouteResult(
        intent="analytical",
        confidence=0.65,
        reasoning=f"Heuristic analytical fallback ({reason}).",
        requires_chart=has_analytical,
        sql_subquery_hint=question,
    )


class QueryRouter:
    """Classify natural-language analytics questions into analytical, semantic, or hybrid."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client

    def route(
        self,
        question: str,
        *,
        history: Sequence[ChatMessageOut] | None = None,
    ) -> QueryRouteResult:
        """Route `question` using LLM structured JSON, with deterministic fallback on failure."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("question must not be empty")

        if self.llm_client is None:
            return _heuristic_route(cleaned, reason="no llm_client configured")

        prompt_parts: list[str] = []
        history_block = format_history_for_prompt(history)
        if history_block:
            prompt_parts.append(f"Recent conversation history:\n{history_block}")
        prompt_parts.append(f"Current user question:\n{cleaned}")
        prompt_parts.append(
            'Respond strictly with JSON: {"intent": "<analytical|semantic|hybrid>", '
            '"confidence": 0.95, "reasoning": "<short justification>", '
            '"requires_chart": false, "sql_subquery_hint": null, "semantic_subquery_hint": null}'
        )
        prompt = "\n\n".join(prompt_parts)

        try:
            result = self.llm_client.generate_json(
                prompt,
                system_prompt=_ROUTER_SYSTEM_PROMPT,
                response_model=QueryRouteResult,
                temperature=0.0,
            )
            assert isinstance(result, QueryRouteResult)
        except MissingAPIKeyError:
            raise
        except Exception as exc:
            logger.warning(
                "QueryRouter LLM call failed (%s: %s); using deterministic heuristic fallback.",
                type(exc).__name__,
                exc,
            )
            return _heuristic_route(cleaned, reason=type(exc).__name__)

        if result.intent == "hybrid":
            sql_hint = (result.sql_subquery_hint or cleaned).strip()
            if "doc_id" not in sql_hint.lower():
                sql_hint = f"{sql_hint} (Always include d.doc_id in SELECT.)"
            result = result.model_copy(
                update={
                    "sql_subquery_hint": sql_hint,
                    "semantic_subquery_hint": (result.semantic_subquery_hint or cleaned).strip(),
                }
            )
        return result
