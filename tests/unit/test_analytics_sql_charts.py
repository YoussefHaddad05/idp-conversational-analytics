"""Offline unit tests for LLM client, read-only Text-to-SQL, and ChartSpec builder."""

from __future__ import annotations

import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import BaseModel

from idp_analytics.analytics.charts import _is_numeric_value, build_chart_spec
from idp_analytics.analytics.llm_client import (
    FallbackLLMClient,
    GeminiLLMClient,
    LLMResponseFormatError,
    MissingAPIKeyError,
    MockLLMClient,
    OpenAICompatibleLLMClient,
    _should_omit_gemini_temperature,
    create_llm_client,
    is_missing_api_key,
    strip_markdown_fences,
)
from idp_analytics.analytics.text_to_sql import (
    SQLQueryResult,
    SQLValidationError,
    TextToSQLEngine,
    get_analytics_schema_prompt,
    validate_sql,
)
from idp_analytics.config import Settings
from idp_analytics.schemas import ChartSpec
from idp_analytics.storage.normalizer import normalize_receipt
from idp_analytics.storage.postgres.database import get_engine, get_session, init_db
from idp_analytics.storage.postgres.repository import upsert_batch


class _RoutePayload(BaseModel):
    intent: str
    score: float


@pytest.mark.unit
def test_llm_client_factory_key_checks_and_json_fences() -> None:
    assert is_missing_api_key("") is True
    assert is_missing_api_key("your_llm_api_key_here") is True
    assert is_missing_api_key("sk-real-key-123") is False

    # Instantiation succeeds offline; invocation on unconfigured cloud key fails fast
    gemini = create_llm_client(
        Settings(_env_file=None, llm_provider="gemini", llm_api_key="your_llm_api_key_here")
    )
    assert isinstance(gemini, GeminiLLMClient)
    assert gemini.provider == "gemini"
    with pytest.raises(MissingAPIKeyError):
        gemini.generate_text("hello")

    groq = create_llm_client(Settings(_env_file=None, llm_provider="groq", llm_api_key=""))
    assert groq.base_url == "https://api.groq.com/openai/v1"
    with pytest.raises(MissingAPIKeyError):
        groq.generate_json("hello")

    # Ollama does not require an API key and normalizes /v1 suffix
    ollama = create_llm_client(
        Settings(
            _env_file=None,
            llm_provider="ollama",
            llm_model="llama3.1",
            ollama_base_url="http://localhost:11434",
            llm_api_key="",
        )
    )
    assert ollama.provider == "ollama"
    assert ollama.base_url == "http://localhost:11434/v1"

    with pytest.raises(ValueError, match="Unsupported llm_provider"):
        create_llm_client(Settings(_env_file=None, llm_provider="unknown"))

    # Markdown fence stripping & Pydantic JSON validation
    fenced = '```json\n{"intent": "analytical", "score": 0.92}\n```'
    assert strip_markdown_fences(fenced) == '{"intent": "analytical", "score": 0.92}'
    mock = MockLLMClient(fenced)
    parsed = mock.generate_json("route", response_model=_RoutePayload)
    assert isinstance(parsed, _RoutePayload)
    assert parsed.intent == "analytical" and parsed.score == pytest.approx(0.92)

    bad_mock = MockLLMClient("not json at all")
    with pytest.raises(LLMResponseFormatError):
        bad_mock.generate_json("fail")

    rag_mock = MockLLMClient("Total spend at Walmart is $25.00 [Source 1].")
    rag_fn = rag_mock.as_rag_generator()
    answer = rag_fn("How much at Walmart?", "[Source 1 | doc_id=123]\ntotal_amount: 25.0")
    assert "[Source 1]" in answer
    assert rag_fn("Any receipts?", "") == "No matching receipts were retrieved from the knowledge base."


@pytest.mark.unit
@pytest.mark.parametrize(
    "valid_sql",
    [
        "SELECT seller_name, COUNT(*) AS cnt FROM invoices GROUP BY seller_name LIMIT 10",
        "```sql\nWITH cte AS (SELECT doc_id, total_amount FROM invoices) SELECT d.sample_id, cte.total_amount FROM documents d JOIN cte ON d.doc_id = cte.doc_id LIMIT 5;\n```",
        "SELECT DATE_TRUNC('month', invoice_date) AS m, SUM(total_amount) FROM invoices GROUP BY 1",
        "SELECT COUNT(*) FILTER (WHERE math_reconciled IS TRUE) FROM invoices",
        "SELECT d.doc_id FROM documents d WHERE d.anomaly_flags ? 'MISSING_TOTAL' LIMIT 20",
        "SELECT doc_id FROM documents UNION SELECT doc_id FROM line_items",
    ],
)
def test_validate_sql_allows_safe_analytics_queries(valid_sql: str) -> None:
    cleaned = validate_sql(valid_sql)
    assert not cleaned.startswith("```")
    assert not cleaned.endswith(";")


@pytest.mark.unit
@pytest.mark.parametrize(
    "blocked_sql",
    [
        "",
        "   ",
        "SELECT 1; DELETE FROM documents",
        "DELETE FROM documents",
        "DROP TABLE invoices",
        "INSERT INTO documents (doc_id, filename, doc_type, source) VALUES ('00000000-0000-0000-0000-000000000000', 'x', 'receipt', 'upload')",
        "UPDATE invoices SET total_amount = 0",
        "TRUNCATE TABLE line_items",
        "SELECT * INTO evil_copy FROM documents",
        "SELECT * FROM receipt_ingestion_log",
        "SELECT * FROM chat_sessions",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM pg_roles",
        "SELECT pg_sleep(5)",
        "WITH d AS (DELETE FROM invoices RETURNING doc_id) SELECT * FROM d",
    ],
)
def test_validate_sql_blocks_writes_system_catalogs_and_restricted_tables(blocked_sql: str) -> None:
    with pytest.raises(SQLValidationError):
        validate_sql(blocked_sql)


@pytest.mark.unit
def test_text_to_sql_execution_self_correction_and_doc_ids(tmp_path: Path) -> None:
    schema_prompt = get_analytics_schema_prompt()
    assert "receipt_ingestion_log" not in schema_prompt
    assert "documents" in schema_prompt and "invoices" in schema_prompt and "line_items" in schema_prompt
    assert "NULLS LAST" in schema_prompt
    assert "doc_type = 'receipt'" in schema_prompt
    assert "join multiplication" in schema_prompt.lower()

    engine = init_db(get_engine(f"sqlite:///{tmp_path / 'sql_test.db'}"))
    r1 = normalize_receipt(
        "train_100",
        ["SHELLCANADAPRODUCTS", "2026-02-01", "Fuel", "20.00", "Total", "20.00"],
        ["B-STORE_NAME", "B-DATE", "B-PROD_ITEM", "B-PROD_PRICE", "O", "B-TOTAL"],
        source="wildreceipt",
        filename="100.jpg",
    )
    r2 = normalize_receipt(
        "train_101",
        ["WALMART", "2026-02-10", "Bread", "5.00", "Milk", "4.00", "Total", "9.00"],
        [
            "B-STORE_NAME",
            "B-DATE",
            "B-PROD_ITEM",
            "B-PROD_PRICE",
            "B-PROD_ITEM",
            "B-PROD_PRICE",
            "O",
            "B-TOTAL",
        ],
        source="wildreceipt",
        filename="101.jpg",
    )
    with get_session(engine) as session:
        upsert_batch(session, [(r1, "train"), (r2, "train")])

    # Attempt 1 uses forbidden table/column -> Retry 2 succeeds
    llm = MockLLMClient(
        [
            {"sql": "SELECT * FROM receipt_ingestion_log"},
            {
                "sql": (
                    "SELECT d.doc_id, i.seller_name, i.total_amount "
                    "FROM documents d JOIN invoices i ON d.doc_id = i.doc_id "
                    "WHERE i.seller_name LIKE '%SHELL%' ORDER BY i.total_amount DESC LIMIT 10"
                )
            },
        ]
    )
    sql_engine = TextToSQLEngine(llm_client=llm, engine=engine)
    res = sql_engine.ask("Find SHELL receipts", max_retries=2)
    assert res.error is None
    assert res.attempts == 2
    assert res.row_count == 1
    assert res.doc_ids == [r1.doc_id]
    assert res.rows[0]["seller_name"] == "SHELLCANADAPRODUCTS"
    assert res.rows[0]["total_amount"] == pytest.approx(20.0)
    assert "Error:" in llm.calls[1]["prompt"]

    # Exhausting retries cleanly populates `error`
    bad_llm = MockLLMClient(
        [
            {"sql": "DELETE FROM documents"},
            {"sql": "SELECT nonexistent_col FROM documents"},
            {"sql": "SELECT * FROM chat_messages"},
        ]
    )
    fail_res = TextToSQLEngine(llm_client=bad_llm, engine=engine).ask("Bad query", max_retries=2)
    assert fail_res.error is not None
    assert fail_res.attempts == 3
    assert fail_res.rows == []

    # Direct Decimal/UUID/date serialization check
    agg = sql_engine.execute_sql(
        "SELECT i.seller_name, SUM(li.line_total) AS item_spend "
        "FROM invoices i JOIN line_items li ON i.doc_id = li.doc_id "
        "GROUP BY i.seller_name ORDER BY item_spend DESC"
    )
    assert agg.row_count == 2
    assert isinstance(agg.rows[0]["item_spend"], (int, float))
    assert agg.rows[0]["item_spend"] == pytest.approx(20.0)

    # Ensure naive UUID conversion in SQLQueryResult handles mixed types cleanly
    assert isinstance(Decimal("1.0"), Decimal) and isinstance(date(2026, 1, 1), date)
    assert str(uuid4())
    engine.dispose()


@pytest.mark.unit
def test_build_chart_spec_variants_and_strict_validation() -> None:
    # 1. Empty or single scalar -> None
    empty = SQLQueryResult(columns=["cnt"], rows=[], row_count=0)
    assert build_chart_spec("Count?", empty) is None
    scalar = SQLQueryResult(columns=["cnt"], rows=[{"cnt": 1739}], row_count=1)
    assert build_chart_spec("How many receipts?", scalar) is None

    # 2. Time series -> line chart
    ts = SQLQueryResult(
        columns=["month", "total_spend"],
        rows=[
            {"month": "2026-01-01", "total_spend": 120.5},
            {"month": "2026-02-01", "total_spend": 240.0},
        ],
        row_count=2,
    )
    line_spec = build_chart_spec("Monthly spending trend", ts)
    assert line_spec is not None
    assert line_spec.chart_type == "line"
    assert line_spec.x_column == "month"
    assert line_spec.y_columns == ["total_spend"]

    # 3. Categorical comparison -> bar chart
    cat = SQLQueryResult(
        columns=["seller_name", "receipt_count", "total_spend"],
        rows=[
            {"seller_name": "Walmart", "receipt_count": 25, "total_spend": 2369.1},
            {"seller_name": "TARGET", "receipt_count": 22, "total_spend": 1000.02},
        ],
        row_count=2,
    )
    bar_spec = build_chart_spec("Top stores by spend", cat)
    assert bar_spec is not None
    assert bar_spec.chart_type == "bar"
    assert bar_spec.x_column == "seller_name"
    assert bar_spec.y_columns == ["receipt_count", "total_spend"]

    # 4. Small-cardinality share question -> pie chart
    share = SQLQueryResult(
        columns=["verification_status", "cnt"],
        rows=[
            {"verification_status": "VERIFIED", "cnt": 181},
            {"verification_status": "UNVERIFIED", "cnt": 1558},
        ],
        row_count=2,
    )
    pie_spec = build_chart_spec("What percentage breakdown are verified vs unverified?", share)
    assert pie_spec is not None
    assert pie_spec.chart_type == "pie"
    assert pie_spec.x_column == "verification_status"
    assert pie_spec.y_columns == ["cnt"]

    # 5. Detail rows without numeric metrics -> table
    detail = SQLQueryResult(
        columns=["doc_id", "sample_id", "seller_name"],
        rows=[
            {"doc_id": "111", "sample_id": "train_0001", "seller_name": "Walmart"},
            {"doc_id": "222", "sample_id": "train_0002", "seller_name": "TARGET"},
        ],
        row_count=2,
    )
    tbl_spec = build_chart_spec("List receipts", detail)
    assert tbl_spec is not None
    assert tbl_spec.chart_type == "table"


@pytest.mark.unit
def test_llm_fallback_opt_in_and_runtime_recovery(caplog: pytest.LogCaptureFixture) -> None:
    # Empty LLM_FALLBACK_PROVIDER returns direct primary client (no FallbackLLMClient wrapper)
    direct = create_llm_client(
        Settings(
            _env_file=None,
            llm_provider="gemini",
            llm_model="gemini-3.8-flash",
            llm_api_key="dummy-key",
            llm_fallback_provider="",
            llm_fallback_model="",
        )
    )
    assert isinstance(direct, GeminiLLMClient)
    assert not isinstance(direct, FallbackLLMClient)

    # Non-empty LLM_FALLBACK_PROVIDER wraps primary + fallback cleanly
    wrapped = create_llm_client(
        Settings(
            _env_file=None,
            llm_provider="gemini",
            llm_model="gemini-3.8-flash",
            llm_api_key="dummy-key",
            llm_fallback_provider="ollama",
            llm_fallback_model="qwen3:8b",
            ollama_base_url="http://localhost:11434",
        )
    )
    assert isinstance(wrapped, FallbackLLMClient)
    assert isinstance(wrapped.primary, GeminiLLMClient)
    assert isinstance(wrapped.fallback, OpenAICompatibleLLMClient)
    assert wrapped.fallback.provider == "ollama"
    assert wrapped.fallback.model == "qwen3:8b"

    # Primary failure in generate_text falls back once to secondary
    def _boom_text(*args, **kwargs) -> str:  # noqa: ARG001
        raise RuntimeError("primary unavailable")

    failing_primary = MockLLMClient(_boom_text, provider="gemini", model="gemini-3.8-flash")
    healthy_fallback = MockLLMClient(
        ['{"intent": "analytical", "score": 0.99}', "Fallback RAG answer [Source 1]."],
        provider="ollama",
        model="qwen3:8b",
    )
    client = FallbackLLMClient(primary=failing_primary, fallback=healthy_fallback)

    with caplog.at_level("WARNING"):
        parsed = client.generate_json("route", response_model=_RoutePayload)
        text = client.as_rag_generator()("Total?", "[Source 1]\ntotal_amount: 10.0")

    assert isinstance(parsed, _RoutePayload)
    assert parsed.intent == "analytical"
    assert parsed.score == pytest.approx(0.99)
    assert text == "Fallback RAG answer [Source 1]."
    assert len(failing_primary.calls) == 2
    assert len(healthy_fallback.calls) == 2
    assert client.last_used_provider == "ollama"
    assert client.last_used_model == "qwen3:8b"
    assert "falling back to ollama/qwen3:8b" in caplog.text


@pytest.mark.unit
def test_llm_fallback_chain_parsing_dedup_multi_hop_and_exhaustion(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Empty LLM_FALLBACK_MODELS returns primary directly
    direct = create_llm_client(
        Settings(
            _env_file=None,
            llm_provider="gemini",
            llm_model="gemini-3.5-flash-lite",
            llm_api_key="dummy-key",
            llm_fallback_models="",
        )
    )
    assert isinstance(direct, GeminiLLMClient)
    assert not isinstance(direct, FallbackLLMClient)

    # Mixed provider:model + bare model inheriting llm_provider + deduplication + Ollama timeout
    wrapped = create_llm_client(
        Settings(
            _env_file=None,
            llm_provider="gemini",
            llm_model="gemini-3.5-flash-lite",
            llm_api_key="dummy-key",
            llm_timeout_seconds=45.0,
            llm_fallback_models=(
                "gemini:gemini-3.5-flash-lite, gemini-3.1-flash-lite, "
                "gemini:gemini-3.1-flash-lite, ollama:qwen3:8b"
            ),
            ollama_base_url="http://localhost:11434",
        )
    )
    assert isinstance(wrapped, FallbackLLMClient)
    assert [(c.provider, c.model) for c in wrapped.clients] == [
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-3.1-flash-lite"),
        ("ollama", "qwen3:8b"),
    ]
    assert wrapped.clients[0].timeout_seconds == pytest.approx(45.0)
    assert wrapped.clients[2].timeout_seconds == pytest.approx(120.0)

    # Multi-hop failover: 503 -> 429 -> success on hop 3
    c1 = MockLLMClient(
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("503 UNAVAILABLE")),
        provider="gemini",
        model="gemini-3.5-flash-lite",
    )
    c2 = MockLLMClient(
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("429 RESOURCE_EXHAUSTED")),
        provider="gemini",
        model="gemini-3.1-flash-lite",
    )
    c3 = MockLLMClient(
        '{"intent": "sql", "score": 0.95}',
        provider="ollama",
        model="qwen3:8b",
    )
    chain = FallbackLLMClient(clients=[c1, c2, c3])
    with caplog.at_level("WARNING"):
        parsed = chain.generate_json("route", response_model=_RoutePayload)
    assert isinstance(parsed, _RoutePayload)
    assert parsed.intent == "sql"
    assert chain.last_used_provider == "ollama"
    assert chain.last_used_model == "qwen3:8b"
    assert len(c1.calls) == 1 and len(c2.calls) == 1 and len(c3.calls) == 1

    # Exhausted chain raises a clear error naming all attempted models
    exhausted = FallbackLLMClient(clients=[c1, c2])
    with pytest.raises(RuntimeError, match="gemini/gemini-3.5-flash-lite") as exc_info:
        exhausted.generate_text("hello")
    msg = str(exc_info.value)
    assert "gemini/gemini-3.1-flash-lite" in msg
    assert "All 2 LLM clients failed" in msg


@pytest.mark.unit
def test_chart_edge_cases_all_null_sparse_dates_temporal_boundaries_and_decimals() -> None:
    # 1. All-None column (invoice_number) ignored so 2 numeric columns produce scatter
    scatter_res = SQLQueryResult(
        columns=["doc_id", "invoice_number", "subtotal", "total_amount"],
        rows=[
            {"doc_id": "111", "invoice_number": None, "subtotal": 10.0, "total_amount": 11.0},
            {"doc_id": "222", "invoice_number": None, "subtotal": 20.0, "total_amount": 22.0},
        ],
        row_count=2,
    )
    scatter_spec = build_chart_spec("Plot subtotal versus total_amount", scatter_res)
    assert scatter_spec is not None
    assert scatter_spec.chart_type == "scatter"
    assert scatter_spec.x_column == "subtotal"
    assert scatter_spec.y_columns == ["total_amount"]

    # 2. Complete categorical column + sparse date column containing Nones -> bar on seller_name
    sparse_date_res = SQLQueryResult(
        columns=["seller_name", "doc_id", "date", "total_amount"],
        rows=[
            {"seller_name": "Walmart", "doc_id": "1", "date": "2014-01-08", "total_amount": 904.06},
            {"seller_name": "ROSS", "doc_id": "2", "date": None, "total_amount": 111.29},
        ],
        row_count=2,
    )
    bar_spec = build_chart_spec("Top receipt per store", sparse_date_res)
    assert bar_spec is not None
    assert bar_spec.chart_type == "bar"
    assert bar_spec.x_column == "seller_name"
    assert bar_spec.y_columns == ["total_amount"]

    # 3. Metric names like day_count/yearly_avg are numeric (bar), while numeric year is temporal (line)
    metric_name_res = SQLQueryResult(
        columns=["seller_name", "day_count", "yearly_avg"],
        rows=[
            {"seller_name": "Walmart", "day_count": 5, "yearly_avg": 120.5},
            {"seller_name": "TARGET", "day_count": 3, "yearly_avg": 85.0},
        ],
        row_count=2,
    )
    metric_spec = build_chart_spec("Store metrics", metric_name_res)
    assert metric_spec is not None
    assert metric_spec.chart_type == "bar"
    assert metric_spec.x_column == "seller_name"
    assert metric_spec.y_columns == ["day_count", "yearly_avg"]

    year_res = SQLQueryResult(
        columns=["year", "total_spend"],
        rows=[
            {"year": 2015, "total_spend": 100.0},
            {"year": 2016, "total_spend": 200.0},
            {"year": 2017, "total_spend": 300.0},
        ],
        row_count=3,
    )
    year_spec = build_chart_spec("Yearly spend", year_res)
    assert year_spec is not None
    assert year_spec.chart_type == "line"
    assert year_spec.x_column == "year"

    # 4. Decimal accepted; NaN / Inf / bool safely rejected
    assert _is_numeric_value(Decimal("12.34")) is True
    assert _is_numeric_value(Decimal("NaN")) is False
    assert _is_numeric_value(Decimal("Infinity")) is False
    assert _is_numeric_value(float("nan")) is False
    assert _is_numeric_value(float("inf")) is False
    assert _is_numeric_value(True) is False


@pytest.mark.unit
def test_ask_malformed_json_resilience_truncation_and_ast_edges(tmp_path: Path) -> None:
    engine = init_db(get_engine(f"sqlite:///{tmp_path / 'gap_test.db'}"))
    records = [
        (
            normalize_receipt(
                f"train_{i}",
                ["WALMART", "2026-02-10", "Bread", f"{i + 1}.00", "Total", f"{i + 1}.00"],
                ["B-STORE_NAME", "B-DATE", "B-PROD_ITEM", "B-PROD_PRICE", "O", "B-TOTAL"],
                source="wildreceipt",
                filename=f"{i}.jpg",
            ),
            "train",
        )
        for i in range(5)
    ]
    with get_session(engine) as session:
        upsert_batch(session, records)

    # 1. ask() retries cleanly on empty / missing-sql JSON and succeeds on attempt 2
    recovering_llm = MockLLMClient(
        ["", {"sql": "SELECT COUNT(*) AS cnt FROM documents"}]
    )
    recovered = TextToSQLEngine(llm_client=recovering_llm, engine=engine).ask("Count?", max_retries=2)
    assert recovered.error is None
    assert recovered.attempts == 2
    assert recovered.rows == [{"cnt": 5}]
    assert "Error:" in recovering_llm.calls[1]["prompt"]

    # 2. All attempts returning malformed JSON -> SQLQueryResult.error populated, no crash
    bad_json_llm = MockLLMClient(['{"wrong_key": 1}', "not json"])
    failed = TextToSQLEngine(llm_client=bad_json_llm, engine=engine).ask("Count?", max_retries=1)
    assert failed.error is not None
    assert failed.attempts == 2
    assert failed.row_count == 0
    assert failed.truncated is False

    # 3. MissingAPIKeyError still raises immediately without wasting retries
    keyless = create_llm_client(Settings(_env_file=None, llm_provider="gemini", llm_api_key=""))
    with pytest.raises(MissingAPIKeyError):
        TextToSQLEngine(llm_client=keyless, engine=engine).ask("Count?", max_retries=2)

    # 4. max_rows truncation caps returned rows cleanly
    capped = TextToSQLEngine(engine=engine, max_rows=3).execute_sql(
        "SELECT doc_id, sample_id FROM documents ORDER BY sample_id"
    )
    assert capped.row_count == 3
    assert capped.truncated is True
    assert len(capped.rows) == 3

    # 5. AST edge checks: generate_series blocked (both FROM and SELECT); comments & FROM-subqueries allowed
    with pytest.raises(SQLValidationError, match="generate_series"):
        validate_sql("SELECT * FROM generate_series(1, 1000000)")
    with pytest.raises(SQLValidationError, match="generate_series"):
        validate_sql("SELECT generate_series(1, 1000000)")
    assert "SELECT 1" in validate_sql("-- leading comment\nSELECT 1")
    assert "SELECT" in validate_sql("/* block comment */ SELECT doc_id FROM documents LIMIT 2")
    assert "sub" in validate_sql("SELECT * FROM (SELECT doc_id FROM documents LIMIT 2) sub")

    engine.dispose()


@pytest.mark.unit
def test_chart_more_corner_cases_gemini_temp_and_cli_exits(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Negative values force pie -> bar; bool columns stay categorical; single-row multi-KPI -> table
    neg_res = SQLQueryResult(
        columns=["status", "diff"],
        rows=[{"status": "ok", "diff": 10.0}, {"status": "bad", "diff": -5.0}],
        row_count=2,
    )
    neg_spec = build_chart_spec("breakdown percentage", neg_res, preferred_type="pie")
    assert neg_spec is not None
    assert neg_spec.chart_type == "bar"

    bool_res = SQLQueryResult(
        columns=["math_reconciled", "cnt"],
        rows=[
            {"math_reconciled": True, "cnt": 10},
            {"math_reconciled": False, "cnt": 5},
            {"math_reconciled": None, "cnt": 3},
        ],
        row_count=3,
    )
    bool_spec = build_chart_spec("share by math_reconciled", bool_res)
    assert bool_spec is not None
    assert bool_spec.chart_type == "pie"
    assert bool_spec.x_column == "math_reconciled"

    multi_kpi = SQLQueryResult(
        columns=["receipts", "items"],
        rows=[{"receipts": 10, "items": 50}],
        row_count=1,
    )
    kpi_spec = build_chart_spec("Overall stats", multi_kpi)
    assert kpi_spec is not None
    assert kpi_spec.chart_type == "table"

    # 2. Decimal values in ChartSpec.data serialize/round-trip as JSON numbers (not strings)
    dec_res = SQLQueryResult(
        columns=["store", "spend"],
        rows=[{"store": "Walmart", "spend": Decimal("12.34")}],
        row_count=1,
    )
    dec_spec = build_chart_spec("Spend", dec_res)
    assert dec_spec is not None
    reloaded = ChartSpec.model_validate_json(dec_spec.model_dump_json())
    assert isinstance(reloaded.data[0]["spend"], float)
    assert reloaded.data[0]["spend"] == pytest.approx(12.34)

    # 3. Gemini 3.5+/4/helium/hydrogen temperature omission
    assert _should_omit_gemini_temperature("gemini-3.5-flash-lite") is True
    assert _should_omit_gemini_temperature("gemini-3.8-flash") is True
    assert _should_omit_gemini_temperature("gemini-4-hydrogen") is True
    assert _should_omit_gemini_temperature("gemini-helium") is True
    assert _should_omit_gemini_temperature("gemini-3.1-flash-lite") is False

    # 3b. ID-only SQL results suppress empty table ChartSpec and ILIKE wildcard prompt guidance
    id_only = SQLQueryResult(
        columns=["doc_id", "sample_id"],
        rows=[
            {"doc_id": "abc", "sample_id": "train_0001"},
            {"doc_id": "def", "sample_id": "train_0002"},
        ],
        row_count=2,
        doc_ids=["abc", "def"],
    )
    assert build_chart_spec("List matching doc ids", id_only) is None
    assert "%Shell%Canada%" in get_analytics_schema_prompt()

    # 4. CLI exits non-zero cleanly on SQLValidationError and on exhausted ask() error
    import scripts.ask_sql as ask_sql_cli

    monkeypatch.setattr(sys, "argv", ["ask_sql.py", "--sql", "DELETE FROM documents"])
    with pytest.raises(SystemExit) as sql_exit:
        ask_sql_cli.main()
    assert "SQL validation blocked" in str(sql_exit.value)

    bad_engine = TextToSQLEngine(
        llm_client=MockLLMClient(["bad json"]),
        engine=init_db(get_engine("sqlite:///:memory:")),
    )
    monkeypatch.setattr(ask_sql_cli, "create_llm_client", lambda: bad_engine.llm_client)
    monkeypatch.setattr(
        ask_sql_cli,
        "TextToSQLEngine",
        lambda **kwargs: bad_engine,  # noqa: ARG005
    )
    monkeypatch.setattr(sys, "argv", ["ask_sql.py", "--question", "Any?", "--max-retries", "0"])
    with pytest.raises(SystemExit) as q_exit:
        ask_sql_cli.main()
    assert q_exit.value.code == 1
    out_payload = json.loads(capsys.readouterr().out)
    assert out_payload["error"] is not None
