"""Unified CLI for 3-way conversational analytics (analytical SQL + ChromaDB RAG + hybrid).

Usage:
    python scripts/ask_chat.py --question "What are the top 5 stores by receipt count?"
    python scripts/ask_chat.py --question "Find receipts mentioning air miles" --intent semantic
    python scripts/ask_chat.py --question "Which had the biggest discrepancy?" --session-id <uuid>
"""

from __future__ import annotations

import argparse
import json
import logging

from idp_analytics.analytics.llm_client import LLMResponseFormatError, MissingAPIKeyError
from idp_analytics.analytics.pipeline import ConversationalAnalyticsPipeline
from idp_analytics.schemas import ChatRequest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True, help="Natural-language analytics question.")
    parser.add_argument(
        "--session-id",
        default=None,
        help="Optional UUID of an existing chat session for multi-turn follow-up.",
    )
    parser.add_argument(
        "--intent",
        default=None,
        choices=["analytical", "semantic", "hybrid"],
        help="Optional explicit route override.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Max ChromaDB chunks to retrieve for semantic/hybrid queries.",
    )
    parser.add_argument(
        "--chroma-mode",
        choices=["persistent", "http"],
        default="persistent",
        help="ChromaDB backend mode (local persistent dir or Docker HTTP server).",
    )
    parser.add_argument(
        "--no-persist",
        action="store_true",
        help="Disable PostgreSQL chat_sessions/chat_messages persistence for this run.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print full structured ChatResponse JSON instead of human-readable console output.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

    try:
        pipeline = ConversationalAnalyticsPipeline.from_settings(
            chroma_mode=args.chroma_mode,
            persist_chat=not args.no_persist,
        )
        req = ChatRequest(
            question=args.question,
            session_id=args.session_id,
            top_k=args.top_k,
            intent_override=args.intent,
        )
        resp = pipeline.ask(req)
    except (MissingAPIKeyError, LLMResponseFormatError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Chat pipeline failed: {exc}") from exc

    if args.as_json:
        print(json.dumps(resp.model_dump(mode="json"), indent=2))
    else:
        print(f"\nSession   : {resp.session_id}")
        print(f"Intent    : {resp.intent} (confidence={resp.route.confidence:.2f})")
        if resp.llm_model:
            print(f"Model     : {resp.llm_model}")
        if resp.generated_sql:
            print(f"SQL       : {resp.generated_sql}")
        if resp.chart_spec is not None:
            print(
                f"Chart     : {resp.chart_spec.chart_type} "
                f"(x={resp.chart_spec.x_column}, y={resp.chart_spec.y_columns})"
            )
        print(f"\nAnswer:\n{resp.answer}\n")
        if resp.citations:
            print(f"Citations ({len(resp.citations)}):")
            for idx, c in enumerate(resp.citations[:5], start=1):
                print(
                    f"  [{idx}] doc_id={c.doc_id} | sample_id={c.sample_id} | "
                    f"seller={c.seller_name} | source={c.source_type}"
                )
    if resp.error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
