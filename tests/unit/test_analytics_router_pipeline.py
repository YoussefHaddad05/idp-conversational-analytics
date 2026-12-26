"""Offline unit tests for QueryRouter, ResponseSummarizer, ChatRepository, Pipeline, and ask_chat CLI."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from idp_analytics.analytics.llm_client import (
    MissingAPIKeyError,
    MockLLMClient,
    create_llm_client,
)
from idp_analytics.analytics.pipeline import ConversationalAnalyticsPipeline
from idp_analytics.analytics.rag import RAGResult
from idp_analytics.analytics.router import QueryRouter
from idp_analytics.analytics.summarizer import ResponseSummarizer
from idp_analytics.analytics.text_to_sql import SQLQueryResult, TextToSQLEngine
from idp_analytics.config import Settings
from idp_analytics.schemas import ChartSpec, ChatMessageOut, ChatRequest
from idp_analytics.storage.chroma.store import RetrievedChunk
from idp_analytics.storage.normalizer import normalize_receipt
from idp_analytics.storage.postgres.chat_repository import ChatRepository
from idp_analytics.storage.postgres.database import get_engine, get_session, init_db
from idp_analytics.storage.postgres.repository import upsert_batch


class _StubRAGRetriever:
    """In-memory stub matching RAGRetriever.retrieve() for offline pipeline tests."""

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "doc_ids": list(doc_ids) if doc_ids is not None else None,
                "where": where,
                "min_score": min_score,
            }
        )
        pool = self.chunks
        if doc_ids is not None:
            allowed = set(doc_ids)
            pool = [c for c in pool if c.doc_id in allowed]
        return pool[:top_k]


def _seed_sqlite(tmp_path: Path):
    engine = init_db(get_engine(f"sqlite:///{tmp_path / 'chat_test.db'}"))
    r1 = normalize_receipt(
        "train_1131",
        ["SHELLCANADAPRODUCTS", "2026-02-01", "AIRMILES", "0.00", "Total", "40.00"],
        ["B-STORE_NAME", "B-DATE", "B-PROD_ITEM", "B-PROD_PRICE", "O", "B-TOTAL"],
        source="wildreceipt",
        filename="1131.jpg",
    )
    r2 = normalize_receipt(
        "train_1132",
        ["WALMART", "2026-02-05", "Milk", "4.00", "Total", "10.00"],
        ["B-STORE_NAME", "B-DATE", "B-PROD_ITEM", "B-PROD_PRICE", "O", "B-TOTAL"],
        source="wildreceipt",
        filename="1132.jpg",
    )
    with get_session(engine) as session:
        upsert_batch(session, [(r1, "train"), (r2, "train")])
    return engine, r1, r2


@pytest.mark.unit
def test_query_router_all_routes_history_and_fallbacks() -> None:
    llm = MockLLMClient(
        [
            {
                "intent": "analytical",
                "confidence": 0.96,
                "reasoning": "Top store aggregation",
                "requires_chart": True,
                "sql_subquery_hint": "Top 5 stores by count",
                "semantic_subquery_hint": None,
            },
            {
                "intent": "semantic",
                "confidence": 0.91,
                "reasoning": "Qualitative receipt content",
                "requires_chart": False,
                "sql_subquery_hint": None,
                "semantic_subquery_hint": "receipts mentioning air miles",
            },
            {
                "intent": "hybrid",
                "confidence": 0.93,
                "reasoning": "Needs SQL ranking plus RAG item inspection",
                "requires_chart": True,
                "sql_subquery_hint": "Top 3 mismatched receipts",
                "semantic_subquery_hint": "explain items and anomalies",
            },
        ]
    )
    router = QueryRouter(llm_client=llm)

    r_ana = router.route("Top 5 stores by receipt count")
    assert r_ana.intent == "analytical" and r_ana.requires_chart is True

    r_sem = router.route("Find receipts mentioning air miles")
    assert r_sem.intent == "semantic" and r_sem.semantic_subquery_hint == "receipts mentioning air miles"

    hist = [
        ChatMessageOut(
            message_id="m1",
            session_id="s1",
            role="user",
            content="Show Shell receipts",
            created_at=datetime.now(UTC),
        ),
        ChatMessageOut(
            message_id="m2",
            session_id="s1",
            role="assistant",
            content="Found 2 Shell receipts",
            routed_intent="hybrid",
            retrieved_doc_ids=["doc-1"],
            created_at=datetime.now(UTC),
        ),
    ]
    r_hyb = router.route("Explain what went wrong on those", history=hist)
    assert r_hyb.intent == "hybrid"
    assert "doc_id" in (r_hyb.sql_subquery_hint or "").lower()
    assert "Show Shell receipts" in llm.calls[2]["prompt"]

    # Malformed LLM JSON falls back deterministically without raising
    bad_router = QueryRouter(llm_client=MockLLMClient(["not valid json"]))
    fb_hyb = bad_router.route("Find the top 3 reconciliation_diff receipts and explain what went wrong")
    assert fb_hyb.intent == "hybrid"
    assert "doc_id" in (fb_hyb.sql_subquery_hint or "").lower()

    fb_sem = bad_router.route("Describe the store address on receipts mentioning coffee")
    assert fb_sem.intent == "semantic"

    fb_ana = bad_router.route("How many total receipts exist?")
    assert fb_ana.intent == "analytical"

    # MissingAPIKeyError still raises immediately
    keyless = create_llm_client(Settings(_env_file=None, llm_provider="gemini", llm_api_key=""))
    with pytest.raises(MissingAPIKeyError):
        QueryRouter(llm_client=keyless).route("How many receipts?")


@pytest.mark.unit
def test_response_summarizer_grounding_truncation_currency_and_fallback() -> None:
    empty_res = SQLQueryResult(columns=["doc_id"], rows=[], row_count=0)
    assert ResponseSummarizer(MockLLMClient("should not call")).summarize(
        question="Any?", intent="analytical", sql_result=empty_res
    ) == "No matching receipts were found for your query."

    llm = MockLLMClient(["Top receipt diff is 26100.0 (currency unspecified) [Source 1]."])
    summarizer = ResponseSummarizer(llm_client=llm)
    sql_res = SQLQueryResult(
        sql="SELECT d.doc_id, i.total_amount FROM invoices i JOIN documents d ON i.doc_id = d.doc_id",
        columns=["doc_id", "total_amount"],
        rows=[{"doc_id": "doc-1", "total_amount": 26100.0}],
        row_count=1,
        truncated=True,
        doc_ids=["doc-1"],
    )
    rag_res = RAGResult(
        query="details",
        chunks=[
            RetrievedChunk(
                chunk_id="doc-1:0",
                doc_id="doc-1",
                text="seller_name: Union\ntotal_amount: 26100.0",
                metadata={"doc_id": "doc-1", "seller_name": "Union"},
                score=0.88,
            )
        ],
        doc_ids=["doc-1"],
        context="[Source 1 | doc_id=doc-1]\nseller_name: Union",
    )
    out = summarizer.summarize(
        question="Biggest receipt?",
        intent="hybrid",
        sql_result=sql_res,
        rag_result=rag_res,
    )
    assert "26100.0" in out
    prompt_sent = llm.calls[0]["prompt"]
    sys_sent = llm.calls[0]["system_prompt"] or ""
    assert '"sql_truncated": true' in prompt_sent
    assert "NEVER blindly prepend `$`" in sys_sent
    assert "[Source 1 | doc_id=doc-1]" in prompt_sent

    # LLM failure falls back cleanly to deterministic summary
    def _boom(*args, **kwargs):  # noqa: ARG001
        raise RuntimeError("API unavailable")

    fb_text = ResponseSummarizer(MockLLMClient(_boom)).summarize(
        question="Biggest?",
        intent="hybrid",
        sql_result=SQLQueryResult(
            columns=["doc_id", "total_amount"],
            rows=[
                {"doc_id": "doc-1", "total_amount": 10.0},
                {"doc_id": "doc-2", "total_amount": 20.0},
            ],
            row_count=2,
            truncated=True,
            doc_ids=["doc-1", "doc-2"],
        ),
        rag_result=rag_res,
    )
    assert "2 rows (results truncated)" in fb_text
    assert "[Source 1 | doc_id=doc-1]" in fb_text


@pytest.mark.unit
def test_chat_repository_crud_and_history(tmp_path: Path) -> None:
    engine = init_db(get_engine(f"sqlite:///{tmp_path / 'repo_chat.db'}"))
    repo = ChatRepository(engine=engine)

    sess = repo.create_session()
    assert sess.message_count == 0
    assert sess.title is None

    u_msg = repo.append_message(
        sess.session_id,
        role="user",
        content="What are the top 5 stores by spend?",
    )
    assert u_msg.role == "user"

    chart = ChartSpec(
        chart_type="bar",
        title="Top Stores",
        x_column="seller_name",
        y_columns=["total_spend"],
        data=[{"seller_name": "Walmart", "total_spend": 100.0}],
    )
    a_msg = repo.append_message(
        sess.session_id,
        role="assistant",
        content="Walmart leads with 100.0.",
        routed_intent="analytical",
        generated_sql="SELECT seller_name, SUM(total_amount) AS total_spend FROM invoices GROUP BY 1",
        retrieved_doc_ids=["doc-1"],
        chart_spec=chart,
    )
    assert a_msg.routed_intent == "analytical"
    assert a_msg.chart_spec is not None and a_msg.chart_spec.chart_type == "bar"
    assert a_msg.retrieved_doc_ids == ["doc-1"]

    fetched = repo.get_session(sess.session_id)
    assert fetched is not None
    assert fetched.title == "What are the top 5 stores by spend?"
    assert fetched.message_count == 2

    history = repo.get_history(sess.session_id, limit=10)
    assert [m.role for m in history] == ["user", "assistant"]
    assert len(repo.list_sessions()) == 1

    assert repo.delete_session(sess.session_id) is True
    assert repo.get_session(sess.session_id) is None
    assert repo.delete_session(sess.session_id) is False
    engine.dispose()


@pytest.mark.unit
def test_pipeline_three_routes_hybrid_doc_filter_and_multiturn(tmp_path: Path) -> None:
    engine, r1, r2 = _seed_sqlite(tmp_path)
    repo = ChatRepository(engine=engine)
    stub_rag = _StubRAGRetriever(
        [
            RetrievedChunk(
                chunk_id=f"{r1.doc_id}:0",
                doc_id=r1.doc_id,
                text="seller_name: SHELLCANADAPRODUCTS\nAIRMILES 0.00",
                metadata={
                    "doc_id": r1.doc_id,
                    "sample_id": "train_1131",
                    "seller_name": "SHELLCANADAPRODUCTS",
                    "invoice_date": "2026-02-01",
                    "total_amount": 40.0,
                },
                score=0.92,
            ),
            RetrievedChunk(
                chunk_id=f"{r2.doc_id}:0",
                doc_id=r2.doc_id,
                text="seller_name: WALMART\nMilk 4.00",
                metadata={
                    "doc_id": r2.doc_id,
                    "sample_id": "train_1132",
                    "seller_name": "WALMART",
                    "invoice_date": "2026-02-05",
                    "total_amount": 10.0,
                },
                score=0.81,
            ),
        ]
    )

    # 1. Analytical route
    ana_llm = MockLLMClient(
        [
            {
                "intent": "analytical",
                "confidence": 0.98,
                "reasoning": "Aggregate count",
                "requires_chart": True,
                "sql_subquery_hint": "Count receipts per store",
                "semantic_subquery_hint": None,
            },
            {
                "sql": (
                    "SELECT i.seller_name, COUNT(*) AS cnt FROM invoices i "
                    "GROUP BY i.seller_name ORDER BY cnt DESC"
                )
            },
            "SHELLCANADAPRODUCTS and WALMART each have 1 receipt.",
        ],
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )
    pipe_ana = ConversationalAnalyticsPipeline(
        llm_client=ana_llm,
        sql_engine=TextToSQLEngine(llm_client=ana_llm, engine=engine),
        rag_retriever=stub_rag,  # type: ignore[arg-type]
        chat_repo=repo,
    )
    res_ana = pipe_ana.ask("Store receipt counts")
    assert res_ana.intent == "analytical"
    assert res_ana.chart_spec is not None and res_ana.chart_spec.chart_type == "bar"
    assert res_ana.llm_model == "gemini/gemini-3.5-flash-lite"
    assert len(stub_rag.calls) == 0

    # 2. Semantic route (via intent_override)
    sem_llm = MockLLMClient(["Found SHELLCANADAPRODUCTS with AIRMILES [Source 1]."])
    pipe_sem = ConversationalAnalyticsPipeline(
        llm_client=sem_llm,
        sql_engine=TextToSQLEngine(llm_client=sem_llm, engine=engine),
        rag_retriever=stub_rag,  # type: ignore[arg-type]
        chat_repo=repo,
    )
    res_sem = pipe_sem.ask(
        ChatRequest(question="Find air miles receipt", intent_override="semantic", top_k=3)
    )
    assert res_sem.intent == "semantic"
    assert res_sem.generated_sql is None
    assert stub_rag.calls[-1]["doc_ids"] is None
    assert res_sem.citations[0].doc_id == r1.doc_id

    # 3. Hybrid route WITH doc_ids + follow-up turn in same session
    hyb_llm = MockLLMClient(
        [
            {
                "intent": "hybrid",
                "confidence": 0.95,
                "reasoning": "Needs SQL ranking + RAG details",
                "requires_chart": False,
                "sql_subquery_hint": "Top mismatch receipt with doc_id",
                "semantic_subquery_hint": "what items were purchased",
            },
            {
                "sql": (
                    "SELECT d.doc_id, i.seller_name, i.reconciliation_diff "
                    "FROM documents d JOIN invoices i ON d.doc_id = i.doc_id "
                    "WHERE d.sample_id = 'train_1131'"
                )
            },
            f"train_1131 (SHELLCANADAPRODUCTS) had AIRMILES [Source 1 | doc_id={r1.doc_id}].",
            # Turn 2 follow-up (hybrid without doc_ids column -> unfiltered RAG fallback)
            {
                "intent": "hybrid",
                "confidence": 0.89,
                "reasoning": "Follow-up",
                "requires_chart": False,
                "sql_subquery_hint": "Check count",
                "semantic_subquery_hint": "items summary",
            },
            {"sql": "SELECT COUNT(*) AS cnt FROM documents"},
            "There are 2 receipts total.",
        ]
    )
    pipe_hyb = ConversationalAnalyticsPipeline(
        llm_client=hyb_llm,
        sql_engine=TextToSQLEngine(llm_client=hyb_llm, engine=engine),
        rag_retriever=stub_rag,  # type: ignore[arg-type]
        chat_repo=repo,
    )
    t1 = pipe_hyb.ask("Find top SHELL mismatch and describe items")
    assert t1.intent == "hybrid"
    assert t1.retrieved_doc_ids == [r1.doc_id]
    assert stub_rag.calls[-2]["doc_ids"] == [r1.doc_id] or stub_rag.calls[-1]["doc_ids"] == [r1.doc_id]

    t2 = pipe_hyb.ask(ChatRequest(question="How many total?", session_id=t1.session_id))
    assert t2.session_id == t1.session_id
    # Since Turn 2 SQL returned count without doc_id, RAG cleanly ran unfiltered (doc_ids=None)
    assert stub_rag.calls[-1]["doc_ids"] is None
    assert len(repo.get_history(t1.session_id)) == 4

    # 4. Hybrid route when SQL returns 0 rows skips RAG cleanly
    empty_calls_before = len(stub_rag.calls)
    zero_llm = MockLLMClient(
        [
            {"sql": "SELECT d.doc_id FROM documents d WHERE d.sample_id = 'nope'"},
        ]
    )
    pipe_zero = ConversationalAnalyticsPipeline(
        llm_client=zero_llm,
        sql_engine=TextToSQLEngine(llm_client=zero_llm, engine=engine),
        rag_retriever=stub_rag,  # type: ignore[arg-type]
        persist_chat=False,
    )
    res_zero = pipe_zero.ask(ChatRequest(question="Find nonexistent", intent_override="hybrid"))
    assert res_zero.sql_row_count == 0
    assert len(stub_rag.calls) == empty_calls_before
    assert "No matching receipts" in res_zero.answer
    engine.dispose()


@pytest.mark.unit
def test_ask_chat_cli_json_and_error_handling(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import scripts.ask_chat as ask_chat_cli

    engine, r1, _ = _seed_sqlite(tmp_path)
    llm = MockLLMClient(
        [
            {
                "intent": "analytical",
                "confidence": 0.99,
                "reasoning": "Count",
                "requires_chart": False,
                "sql_subquery_hint": "Count docs",
                "semantic_subquery_hint": None,
            },
            {"sql": "SELECT COUNT(*) AS n FROM documents"},
            "Total documents: 2.",
        ]
    )
    fake_pipe = ConversationalAnalyticsPipeline(
        llm_client=llm,
        sql_engine=TextToSQLEngine(llm_client=llm, engine=engine),
        persist_chat=False,
    )
    monkeypatch.setattr(
        ask_chat_cli.ConversationalAnalyticsPipeline,
        "from_settings",
        classmethod(lambda cls, **kw: fake_pipe),  # noqa: ARG005
    )
    monkeypatch.setattr(sys, "argv", ["ask_chat.py", "--question", "How many docs?", "--json"])
    ask_chat_cli.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["intent"] == "analytical"
    assert payload["sql_rows"] == [{"n": 2}]
    assert payload["answer"] == "Total documents: 2."

    # MissingAPIKeyError produces clean SystemExit without traceback
    def _raise_key(cls, **kw):  # noqa: ARG001
        raise MissingAPIKeyError("LLM_API_KEY missing")

    monkeypatch.setattr(
        ask_chat_cli.ConversationalAnalyticsPipeline,
        "from_settings",
        classmethod(_raise_key),
    )
    monkeypatch.setattr(sys, "argv", ["ask_chat.py", "--question", "Any?"])
    with pytest.raises(SystemExit) as exc_info:
        ask_chat_cli.main()
    assert "LLM_API_KEY missing" in str(exc_info.value)

    # Response with non-null error in --json mode still exits non-zero cleanly
    err_llm = MockLLMClient(
        [
            {
                "intent": "analytical",
                "confidence": 0.99,
                "reasoning": "Count",
                "requires_chart": False,
                "sql_subquery_hint": "Count docs",
                "semantic_subquery_hint": None,
            },
            {"sql": "SELECT nonexistent_column FROM documents"},
            {"sql": "SELECT nonexistent_column FROM documents"},
            {"sql": "SELECT nonexistent_column FROM documents"},
            {"sql": "SELECT nonexistent_column FROM documents"},
        ]
    )
    err_pipe = ConversationalAnalyticsPipeline(
        llm_client=err_llm,
        sql_engine=TextToSQLEngine(llm_client=err_llm, engine=engine),
        persist_chat=False,
    )
    monkeypatch.setattr(
        ask_chat_cli.ConversationalAnalyticsPipeline,
        "from_settings",
        classmethod(lambda cls, **kw: err_pipe),  # noqa: ARG005
    )
    monkeypatch.setattr(sys, "argv", ["ask_chat.py", "--question", "Fail?", "--json"])
    with pytest.raises(SystemExit) as exc_err:
        ask_chat_cli.main()
    assert exc_err.value.code == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["error"]
    assert r1.doc_id
    engine.dispose()


@pytest.mark.unit
def test_pipeline_chroma_failure_degradation_and_router_prompt_calibration(tmp_path: Path) -> None:
    from idp_analytics.analytics.router import _ROUTER_SYSTEM_PROMPT

    assert "Shell Canada" in _ROUTER_SYSTEM_PROMPT and "hybrid" in _ROUTER_SYSTEM_PROMPT
    assert "semantic" in _ROUTER_SYSTEM_PROMPT

    engine, r1, _ = _seed_sqlite(tmp_path)
    repo = ChatRepository(engine=engine)

    class _BrokenRag:
        def retrieve(self, *args, **kwargs):  # noqa: ARG002
            raise ConnectionError("Chroma unreachable")

    # 1. Semantic mode degrades gracefully on Chroma ConnectionError
    sem_pipe = ConversationalAnalyticsPipeline(
        llm_client=MockLLMClient(["unused"]),
        rag_retriever=_BrokenRag(),  # type: ignore[arg-type]
        chat_repo=repo,
    )
    sem_res = sem_pipe.ask(ChatRequest(question="Find coffee receipts", intent_override="semantic"))
    assert sem_res.error is not None and "Chroma unreachable" in sem_res.error
    assert sem_res.citations == []
    assert "unavailable" in sem_res.answer.lower()
    assert len(repo.get_history(sem_res.session_id)) == 2

    # 2. Hybrid mode preserves SQL results, doc_ids, and SQL-grounded summary when Chroma fails
    hyb_llm = MockLLMClient(
        [
            {
                "sql": (
                    "SELECT d.doc_id, i.seller_name, i.total_amount "
                    "FROM documents d JOIN invoices i ON d.doc_id = i.doc_id "
                    "WHERE d.sample_id = 'train_1131'"
                )
            },
            "SHELLCANADAPRODUCTS (train_1131) total is 40.0.",
        ]
    )
    hyb_pipe = ConversationalAnalyticsPipeline(
        llm_client=hyb_llm,
        sql_engine=TextToSQLEngine(llm_client=hyb_llm, engine=engine),
        rag_retriever=_BrokenRag(),  # type: ignore[arg-type]
        chat_repo=repo,
    )
    hyb_res = hyb_pipe.ask(ChatRequest(question="Inspect train_1131", intent_override="hybrid"))
    assert hyb_res.error is not None and "Chroma unreachable" in hyb_res.error
    assert hyb_res.sql_row_count == 1
    assert hyb_res.generated_sql is not None
    assert hyb_res.retrieved_doc_ids == [r1.doc_id]
    assert "40.0" in hyb_res.answer
    assert hyb_res.citations and hyb_res.citations[0].doc_id == r1.doc_id
    engine.dispose()
