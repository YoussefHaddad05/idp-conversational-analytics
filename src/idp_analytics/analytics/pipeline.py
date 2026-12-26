"""Unified 3-way conversational analytics orchestrator (SQL + ChromaDB RAG + Summarizer)."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any, Literal
from uuid import UUID, uuid4

from idp_analytics.analytics.charts import build_chart_spec
from idp_analytics.analytics.llm_client import LLMClient, MissingAPIKeyError, create_llm_client
from idp_analytics.analytics.rag import (
    RAGResult,
    RAGRetriever,
    build_citations,
    format_rag_context,
)
from idp_analytics.analytics.router import QueryRouter, format_history_for_prompt
from idp_analytics.analytics.summarizer import ResponseSummarizer
from idp_analytics.analytics.text_to_sql import SQLQueryResult, TextToSQLEngine
from idp_analytics.config import Settings, get_settings
from idp_analytics.schemas import (
    ChartSpec,
    ChatMessageOut,
    ChatRequest,
    ChatResponse,
    Citation,
    QueryRouteResult,
)
from idp_analytics.storage.chroma.store import ChromaVectorStore, RetrievedChunk
from idp_analytics.storage.postgres.chat_repository import ChatRepository

logger = logging.getLogger(__name__)


def _resolve_llm_label(llm_client: LLMClient | None) -> str | None:
    if llm_client is None:
        return None
    provider = getattr(llm_client, "last_used_provider", None) or getattr(llm_client, "provider", None)
    model = getattr(llm_client, "last_used_model", None) or getattr(llm_client, "model", None)
    if provider and model:
        return f"{provider}/{model}"
    return model or provider


def _chunks_to_citations(
    chunks: Sequence[RetrievedChunk],
    *,
    source_type: Literal["sql", "rag", "hybrid"],
) -> list[Citation]:
    by_doc: dict[str, Citation] = {}
    for chunk in chunks:
        meta = chunk.metadata
        existing = by_doc.get(chunk.doc_id)
        if existing is not None:
            if chunk.score is not None and (existing.score is None or chunk.score > existing.score):
                by_doc[chunk.doc_id] = existing.model_copy(
                    update={"score": chunk.score, "snippet": chunk.text[:280]}
                )
            continue
        raw_total = meta.get("total_amount")
        total_val = float(raw_total) if isinstance(raw_total, (int, float)) else None
        raw_date = meta.get("invoice_date")
        raw_sample = meta.get("sample_id")
        raw_seller = meta.get("seller_name")
        by_doc[chunk.doc_id] = Citation(
            doc_id=chunk.doc_id,
            sample_id=str(raw_sample) if raw_sample is not None else None,
            seller_name=str(raw_seller) if raw_seller is not None else None,
            invoice_date=str(raw_date) if raw_date is not None else None,
            total_amount=total_val,
            snippet=chunk.text[:280],
            score=chunk.score,
            source_type=source_type,
        )
    return list(by_doc.values())


def _sql_rows_to_citations(
    sql_result: SQLQueryResult,
    *,
    source_type: Literal["sql", "rag", "hybrid"],
    exclude_doc_ids: set[str] | None = None,
) -> list[Citation]:
    if not sql_result.doc_ids:
        return []
    seen = set(exclude_doc_ids or ())
    citations: list[Citation] = []
    for row in sql_result.rows:
        raw_id = row.get("doc_id")
        if raw_id is None:
            continue
        did = str(raw_id)
        if did in seen:
            continue
        seen.add(did)
        raw_total = row.get("total_amount")
        total_val = float(raw_total) if isinstance(raw_total, (int, float)) else None
        raw_date = row.get("invoice_date") or row.get("date")
        citations.append(
            Citation(
                doc_id=did,
                sample_id=str(row["sample_id"]) if row.get("sample_id") is not None else None,
                seller_name=str(row["seller_name"]) if row.get("seller_name") is not None else None,
                invoice_date=str(raw_date) if raw_date is not None else None,
                total_amount=total_val,
                snippet=", ".join(f"{k}={v}" for k, v in row.items() if k != "doc_id")[:240],
                score=None,
                source_type=source_type,
            )
        )
    return citations


def _with_history_context(base_question: str, history: Sequence[ChatMessageOut]) -> str:
    hist = format_history_for_prompt(history, limit=4)
    if not hist:
        return base_question
    return f"Conversation context:\n{hist}\n\nCurrent request:\n{base_question}"


def _build_rag_result(query: str, chunks: Sequence[RetrievedChunk]) -> RAGResult:
    chunk_list = list(chunks)
    citations = build_citations(chunk_list)
    return RAGResult(
        query=query,
        answer=None,
        chunks=chunk_list,
        doc_ids=[entry["doc_id"] for entry in citations],
        context=format_rag_context(chunk_list),
        citations=citations,
    )


class ConversationalAnalyticsPipeline:
    """Orchestrate 3-way routing, Text-to-SQL, ChromaDB RAG, charts, summarization, and chat storage."""

    def __init__(
        self,
        *,
        llm_client: LLMClient | None = None,
        sql_engine: TextToSQLEngine | None = None,
        rag_retriever: RAGRetriever | None = None,
        router: QueryRouter | None = None,
        summarizer: ResponseSummarizer | None = None,
        chat_repo: ChatRepository | None = None,
        persist_chat: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.sql_engine = sql_engine or (
            TextToSQLEngine(llm_client=llm_client) if llm_client is not None else None
        )
        self.rag_retriever = rag_retriever
        self.router = router or QueryRouter(llm_client=llm_client)
        self.summarizer = summarizer or ResponseSummarizer(llm_client=llm_client)
        self.chat_repo = chat_repo
        self.persist_chat = persist_chat

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        chroma_mode: Literal["persistent", "http"] = "persistent",
        persist_chat: bool = True,
    ) -> ConversationalAnalyticsPipeline:
        """Build a live pipeline from `.env` / Settings using Postgres and ChromaDB."""
        cfg = settings or get_settings()
        llm = create_llm_client(cfg)
        store = ChromaVectorStore.from_settings(cfg, mode=chroma_mode)
        rag = RAGRetriever(store, generator=llm.as_rag_generator())
        sql = TextToSQLEngine(llm_client=llm)
        repo = ChatRepository() if persist_chat else None
        return cls(
            llm_client=llm,
            sql_engine=sql,
            rag_retriever=rag,
            router=QueryRouter(llm_client=llm),
            summarizer=ResponseSummarizer(llm_client=llm),
            chat_repo=repo,
            persist_chat=persist_chat,
        )

    def _prepare_session(
        self,
        req: ChatRequest,
        *,
        persist: bool,
    ) -> tuple[str, list[ChatMessageOut]]:
        if not persist or self.chat_repo is None:
            return req.session_id or str(uuid4()), []

        target_sid: str | None = None
        if req.session_id:
            try:
                target_sid = str(UUID(str(req.session_id).strip()))
            except ValueError:
                target_sid = None

        if target_sid is None:
            created = self.chat_repo.create_session()
            session_id = created.session_id
            history: list[ChatMessageOut] = []
        else:
            existing = self.chat_repo.get_session(target_sid)
            if existing is None:
                self.chat_repo.create_session(session_id=target_sid)
                history = []
            else:
                history = self.chat_repo.get_history(target_sid, limit=6)
            session_id = target_sid

        self.chat_repo.append_message(session_id, role="user", content=req.question)
        return session_id, history

    def ask(
        self,
        request: ChatRequest | str,
        *,
        persist_chat: bool | None = None,
    ) -> ChatResponse:
        """Route a conversational query across analytical, semantic, or hybrid tracks."""
        t0 = time.perf_counter()
        req = ChatRequest(question=request) if isinstance(request, str) else request
        eff_persist = self.persist_chat if persist_chat is None else persist_chat

        session_id, history = self._prepare_session(req, persist=eff_persist)

        if req.intent_override is not None:
            sql_hint = req.question if req.intent_override in {"analytical", "hybrid"} else None
            if req.intent_override == "hybrid" and sql_hint and "doc_id" not in sql_hint.lower():
                sql_hint = f"{sql_hint} (Always include d.doc_id in SELECT.)"
            route = QueryRouteResult(
                intent=req.intent_override,
                confidence=1.0,
                reasoning="Explicit intent_override supplied.",
                requires_chart=req.intent_override == "analytical",
                sql_subquery_hint=sql_hint,
                semantic_subquery_hint=(
                    req.question if req.intent_override in {"semantic", "hybrid"} else None
                ),
            )
        else:
            route = self.router.route(req.question, history=history)

        sql_result: SQLQueryResult | None = None
        chart_spec: ChartSpec | None = None
        rag_result: RAGResult | None = None
        citations: list[Citation] = []
        retrieved_doc_ids: list[str] = []
        error_msg: str | None = None

        if route.intent == "analytical":
            if self.sql_engine is None:
                raise RuntimeError("Analytical route requires a configured `sql_engine`.")
            sql_q = _with_history_context(route.sql_subquery_hint or req.question, history)
            sql_result = self.sql_engine.ask(sql_q)
            chart_spec = build_chart_spec(req.question, sql_result)
            error_msg = sql_result.error
            citations = _sql_rows_to_citations(sql_result, source_type="sql")
            retrieved_doc_ids = list(sql_result.doc_ids)

        elif route.intent == "semantic":
            if self.rag_retriever is None:
                raise RuntimeError("Semantic route requires a configured `rag_retriever`.")
            sem_q = _with_history_context(route.semantic_subquery_hint or req.question, history)
            try:
                chunks = self.rag_retriever.retrieve(sem_q, top_k=req.top_k)
                rag_result = _build_rag_result(sem_q, chunks)
                citations = _chunks_to_citations(chunks, source_type="rag")
                retrieved_doc_ids = [c.doc_id for c in citations]
            except MissingAPIKeyError:
                raise
            except Exception as exc:
                logger.warning(
                    "Semantic ChromaDB retrieval failed (%s: %s).", type(exc).__name__, exc
                )
                error_msg = f"Semantic retrieval unavailable: {exc}"

        else:  # hybrid
            if self.sql_engine is None:
                raise RuntimeError("Hybrid route requires a configured `sql_engine`.")
            base_sql_hint = (route.sql_subquery_hint or req.question).strip()
            if "doc_id" not in base_sql_hint.lower():
                base_sql_hint = f"{base_sql_hint} (Always include d.doc_id in SELECT.)"
            sql_q = _with_history_context(base_sql_hint, history)
            sql_result = self.sql_engine.ask(sql_q)
            chart_spec = build_chart_spec(req.question, sql_result)
            error_msg = sql_result.error

            if self.rag_retriever is not None and (sql_result.row_count > 0 or sql_result.error):
                sem_q = _with_history_context(
                    route.semantic_subquery_hint or req.question,
                    history,
                )
                doc_filter = sql_result.doc_ids[:50] if sql_result.doc_ids else None
                try:
                    chunks = self.rag_retriever.retrieve(
                        sem_q,
                        top_k=req.top_k,
                        doc_ids=doc_filter,
                    )
                    rag_result = _build_rag_result(sem_q, chunks)
                    citations = _chunks_to_citations(chunks, source_type="hybrid")
                except MissingAPIKeyError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Hybrid ChromaDB retrieval failed (%s: %s).", type(exc).__name__, exc
                    )
                    rag_err = f"RAG context retrieval unavailable: {exc}"
                    error_msg = f"{error_msg}; {rag_err}" if error_msg else rag_err

            rag_ids = {c.doc_id for c in citations}
            citations.extend(
                _sql_rows_to_citations(
                    sql_result,
                    source_type="hybrid",
                    exclude_doc_ids=rag_ids,
                )
            )
            retrieved_doc_ids = list(
                dict.fromkeys([*sql_result.doc_ids, *(c.doc_id for c in citations)])
            )

        if route.intent == "semantic" and error_msg is not None:
            answer = f"Semantic search is currently unavailable ({error_msg}). Please try again later."
        else:
            answer = self.summarizer.summarize(
                question=req.question,
                intent=route.intent,
                sql_result=sql_result,
                chart_spec=chart_spec,
                rag_result=rag_result,
                history=history,
            )

        generated_sql = sql_result.sql if (sql_result is not None and req.include_sql) else None
        saved_msg_id: str | None = None
        if eff_persist and self.chat_repo is not None:
            saved = self.chat_repo.append_message(
                session_id,
                role="assistant",
                content=answer,
                routed_intent=route.intent,
                generated_sql=generated_sql,
                retrieved_doc_ids=retrieved_doc_ids,
                chart_spec=chart_spec,
            )
            saved_msg_id = saved.message_id

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        sql_rows: list[dict[str, Any]] = sql_result.rows if sql_result is not None else []

        return ChatResponse(
            session_id=session_id,
            message_id=saved_msg_id,
            question=req.question,
            intent=route.intent,
            route=route,
            answer=answer,
            generated_sql=generated_sql,
            sql_rows=sql_rows,
            sql_row_count=sql_result.row_count if sql_result is not None else 0,
            sql_truncated=sql_result.truncated if sql_result is not None else False,
            chart_spec=chart_spec,
            citations=citations,
            retrieved_doc_ids=retrieved_doc_ids,
            llm_model=_resolve_llm_label(self.llm_client),
            latency_ms=latency_ms,
            error=error_msg,
        )
