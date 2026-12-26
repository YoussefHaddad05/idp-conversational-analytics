"""Safe AST-validated read-only Text-to-SQL engine for PostgreSQL analytics."""

from __future__ import annotations

import time
from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

import sqlglot
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, text
from sqlglot import exp

from idp_analytics.analytics.llm_client import (
    LLMClient,
    LLMResponseFormatError,
    MissingAPIKeyError,
    strip_markdown_fences,
)
from idp_analytics.storage.postgres.database import get_readonly_engine

ALLOWED_ANALYTICS_TABLES = frozenset({"documents", "invoices", "line_items"})

_FORBIDDEN_AST_NODES: tuple[type[exp.Expr], ...] = tuple(
    cls
    for _name in (
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Alter",
        "Create",
        "Command",
        "Commit",
        "Rollback",
        "Grant",
        "Revoke",
        "Copy",
        "TruncateTable",
        "Set",
        "Into",
        "Lock",
        "Cache",
        "LoadData",
        "Analyze",
        "Explain",
    )
    if (cls := getattr(exp, _name, None)) is not None
)

_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "pg_sleep",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "lo_import",
        "lo_export",
        "lo_get",
        "lo_put",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "query_to_xml",
        "inet_server_addr",
        "current_setting",
        "set_config",
        "generate_series",
        "exploding_generate_series",
    }
)


class SQLValidationError(ValueError):
    """Raised when generated or user SQL violates strict read-only safety rules."""


class SQLQueryResult(BaseModel):
    """Structured result returned by `TextToSQLEngine.execute_sql` or `.ask`."""

    model_config = ConfigDict(extra="forbid")

    question: str = ""
    sql: str = ""
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    doc_ids: list[str] = Field(default_factory=list)
    attempts: int = 1
    execution_ms: float = 0.0
    error: str | None = None


def get_analytics_schema_prompt() -> str:
    """Return the PostgreSQL schema & WildReceipt querying guide for the Text-to-SQL LLM."""
    return """You are a PostgreSQL 16 data analyst writing read-only SELECT queries.

Allowed tables (NO OTHER TABLES EXIST for analytics):
1. documents (alias d):
   - doc_id UUID PRIMARY KEY
   - sample_id VARCHAR(128) UNIQUE (e.g., 'train_1131')
   - filename VARCHAR(512)
   - doc_type VARCHAR(32) ('receipt' | 'invoice' | 'report')
   - source VARCHAR(32) ('wildreceipt' | 'upload')
   - split VARCHAR(32) ('train' | 'val' | 'test' | NULL)
   - upload_timestamp TIMESTAMPTZ
   - raw_text TEXT
   - summary TEXT
   - extraction_model VARCHAR(64)
   - source_model VARCHAR(64)
   - avg_confidence DOUBLE PRECISION
   - needs_review BOOLEAN
   - status VARCHAR(32) ('processed' | 'needs_review' | 'verified' | 'failed')
   - verification_status VARCHAR(16) ('VERIFIED' | 'UNVERIFIED')
   - ocr_recheck VARCHAR(16)
   - anomaly_flags JSONB (array of strings, e.g. d.anomaly_flags ? 'MISSING_TOTAL')
   - corrections JSONB
   - field_confidences JSONB

2. invoices (alias i):
   - doc_id UUID PRIMARY KEY REFERENCES documents(doc_id)
   - invoice_number VARCHAR(128)
   - seller_name VARCHAR(256)
   - seller_address TEXT
   - seller_phone VARCHAR(64)
   - seller_email VARCHAR(256)
   - buyer_name VARCHAR(256)
   - buyer_address TEXT
   - invoice_date DATE
   - due_date DATE
   - receipt_time VARCHAR(32)
   - subtotal NUMERIC(12, 2)
   - tax_amount NUMERIC(12, 2)
   - tip_amount NUMERIC(12, 2)
   - discount_amount NUMERIC(12, 2)
   - total_amount NUMERIC(12, 2)
   - estimated_total NUMERIC(12, 2)
   - line_items_sum NUMERIC(12, 2)
   - reconciliation_diff NUMERIC(12, 2)
   - math_reconciled BOOLEAN
   - currency VARCHAR(10)
   - payment_terms TEXT

3. line_items (alias li):
   - item_id UUID PRIMARY KEY
   - doc_id UUID NOT NULL REFERENCES documents(doc_id)
   - description TEXT NOT NULL
   - quantity NUMERIC(12, 3)
   - unit_price NUMERIC(12, 2)
   - line_total NUMERIC(12, 2)

WildReceipt & PostgreSQL Best Practices:
- Output ONE valid PostgreSQL SELECT query (CTEs `WITH ... SELECT` allowed). Never write INSERT, UPDATE, DELETE, DROP, ALTER, or multi-statement SQL.
- All seeded WildReceipt rows use `doc_type = 'receipt'` (even though financial fields live in the `invoices` table with `invoice_date`). Never add `WHERE d.doc_type = 'invoice'` for general database/receipt stats or because a prompt mentions `invoice_date` unless the user explicitly asks for uploaded PDF invoices.
- Avoid join multiplication on `line_items`: never join `line_items` in the same outer `SELECT` as invoice-level aggregates like `AVG(total_amount)` or `SUM(total_amount)` (joining `line_items` duplicates invoice rows and inflates averages/sums). Compute `line_items` counts or sums in a separate CTE or scalar subquery (e.g., `(SELECT COUNT(*) FROM line_items) AS total_line_items`).
- Use case-insensitive partial matching (`ILIKE '%...%'`) on `invoices.seller_name` and `line_items.description`, and ALWAYS replace spaces inside `ILIKE` patterns with `%` wildcards (e.g., use `ILIKE '%Shell%Canada%'`, `ILIKE '%arctic%bulk%'`, `ILIKE '%air%miles%'` — NEVER `ILIKE '%Shell Canada%'` with literal spaces, because WildReceipt OCR frequently strips spaces into tokens like `SHELLCANADAPRODUCTS`, `ARCTIC12KGBULK`, `AIRMILES`, and `MULTIGRAINCHEERIO`).
- Use `li.line_total` for item spend (`unit_price` is usually NULL) and `COALESCE(li.quantity, 1)` for quantities.
- Check `COALESCE(i.total_amount, i.estimated_total)` if a receipt had `MISSING_TOTAL`; `i.math_reconciled` is TRUE when printed amounts balance within $0.01 (`i.reconciliation_diff`).
- Check JSONB anomaly flags with `d.anomaly_flags ? 'FLAG_NAME'` (e.g., `'MISSING_TOTAL'`, `'MATH_MISMATCH'`, `'MISSING_DATE'`, `'PAYMENT_TOTAL_FILTERED'`).
- Always add `NULLS LAST` on `ORDER BY ... DESC` queries (PostgreSQL sorts `NULL`s first on `DESC` by default).
- For top-N spend/store/item rankings, filter out `NULL` group keys and missing amounts (e.g., `WHERE i.seller_name IS NOT NULL AND COALESCE(i.total_amount, i.estimated_total) IS NOT NULL` or `HAVING SUM(...) IS NOT NULL`).
- Include `d.doc_id` when returning receipt-level rows so downstream RAG can cite exact documents.
- Add `LIMIT 100` (or smaller) on non-aggregate row queries.
- Return ONLY the SQL query (no explanation)."""


def _clean_sql_text(sql: str) -> str:
    cleaned = strip_markdown_fences(sql).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    return cleaned


def validate_sql(sql: str) -> str:
    """Parse and strictly validate that `sql` is a single read-only analytics SELECT."""
    cleaned = _clean_sql_text(sql)
    if not cleaned:
        raise SQLValidationError("SQL query is empty.")

    try:
        statements = sqlglot.parse(cleaned, read="postgres")
    except Exception as exc:
        raise SQLValidationError(f"Invalid PostgreSQL syntax: {exc}") from exc

    non_empty = [stmt for stmt in statements if stmt is not None]
    if len(non_empty) != 1:
        raise SQLValidationError(
            f"Expected exactly 1 SQL statement, found {len(non_empty)}."
        )

    stmt = non_empty[0]
    if not isinstance(stmt, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise SQLValidationError(
            f"Only SELECT queries are permitted, got {type(stmt).__name__}."
        )

    cte_names: set[str] = set()
    for node in stmt.walk():
        if isinstance(node, _FORBIDDEN_AST_NODES):
            raise SQLValidationError(
                f"Forbidden SQL operation detected: {type(node).__name__}."
            )
        if isinstance(node, exp.Select) and node.args.get("into") is not None:
            raise SQLValidationError("SELECT ... INTO is forbidden.")
        if isinstance(node, (exp.Func, exp.Anonymous)):
            fn_name = (
                node.name.lower()
                if isinstance(node, exp.Anonymous)
                else node.sql_name().lower()
            )
            if fn_name in _FORBIDDEN_FUNCTIONS:
                raise SQLValidationError(f"Function {fn_name!r} is blocked for safety.")
        if isinstance(node, exp.CTE) and node.alias_or_name:
            cte_names.add(node.alias_or_name.lower())

    for node in stmt.walk():
        if isinstance(node, exp.Table):
            if node.catalog:
                raise SQLValidationError(
                    f"Cross-catalog reference {node.catalog!r} is forbidden."
                )
            schema_name = (node.db or "").lower()
            table_name = (node.name or "").lower()
            if schema_name and schema_name != "public":
                raise SQLValidationError(
                    f"Schema {node.db!r} is not allowed; only public analytics tables are exposed."
                )
            if not table_name:
                raise SQLValidationError("Unnamed table reference is forbidden.")
            if table_name not in ALLOWED_ANALYTICS_TABLES and (
                schema_name or table_name not in cte_names
            ):
                raise SQLValidationError(
                    f"Table {table_name!r} is not in allowlist {sorted(ALLOWED_ANALYTICS_TABLES)}."
                )

    return cleaned


def _serialize_value(value: Any, *, col_name: str = "") -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if (
        col_name.lower() == "doc_id"
        and isinstance(value, str)
        and len(value) == 32
    ):
        try:
            return str(UUID(value))
        except ValueError:
            return value
    return value


class _TextToSQLGenerated(BaseModel):
    sql: str


class TextToSQLEngine:
    """Generate, AST-validate, self-correct, and execute read-only analytics SQL."""

    def __init__(
        self,
        *,
        llm_client: LLMClient | None = None,
        engine: Engine | None = None,
        schema_prompt: str | None = None,
        max_rows: int = 500,
        statement_timeout_ms: int = 10_000,
    ) -> None:
        if max_rows <= 0:
            raise ValueError(f"max_rows must be > 0, got {max_rows}")
        if statement_timeout_ms <= 0:
            raise ValueError(f"statement_timeout_ms must be > 0, got {statement_timeout_ms}")
        self.llm_client = llm_client
        self._engine = engine
        self.schema_prompt = schema_prompt or get_analytics_schema_prompt()
        self.max_rows = max_rows
        self.statement_timeout_ms = statement_timeout_ms

    def _get_engine(self) -> tuple[Engine, bool]:
        if self._engine is not None:
            return self._engine, False
        return get_readonly_engine(), True

    @staticmethod
    def _run_cursor(conn: Any, validated_sql: str, limit: int) -> tuple[list[str], list[Any], bool]:
        res = conn.execute(text(validated_sql))
        try:
            columns = list(res.keys())
            raw_rows = res.fetchmany(limit + 1)
        finally:
            res.close()
        truncated = len(raw_rows) > limit
        if truncated:
            raw_rows = raw_rows[:limit]
        return columns, raw_rows, truncated

    def execute_sql(
        self,
        sql: str,
        *,
        question: str = "",
        max_rows: int | None = None,
        statement_timeout_ms: int | None = None,
    ) -> SQLQueryResult:
        """Validate `sql` and run it against the read-only engine with row/timeout guards."""
        limit = self.max_rows if max_rows is None else max_rows
        timeout_ms = (
            self.statement_timeout_ms if statement_timeout_ms is None else statement_timeout_ms
        )
        if limit <= 0:
            raise ValueError(f"max_rows must be > 0, got {limit}")
        if timeout_ms <= 0:
            raise ValueError(f"statement_timeout_ms must be > 0, got {timeout_ms}")

        validated_sql = validate_sql(sql)
        engine, owns_engine = self._get_engine()
        t0 = time.perf_counter()
        try:
            if engine.dialect.name == "postgresql":
                with engine.begin() as conn:
                    conn.execute(text("SET TRANSACTION READ ONLY"))
                    conn.execute(text(f"SET LOCAL statement_timeout = {int(timeout_ms)}"))
                    columns, raw_rows, truncated = self._run_cursor(conn, validated_sql, limit)
            else:
                with engine.connect() as conn:
                    columns, raw_rows, truncated = self._run_cursor(conn, validated_sql, limit)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        finally:
            if owns_engine:
                engine.dispose()

        rows: list[dict[str, Any]] = [
            {
                col: _serialize_value(val, col_name=col)
                for col, val in zip(columns, raw_row, strict=True)
            }
            for raw_row in raw_rows
        ]
        doc_ids: list[str] = []
        if "doc_id" in columns:
            seen: set[str] = set()
            for row in rows:
                did = row.get("doc_id")
                if did is not None:
                    s_did = str(did)
                    if s_did not in seen:
                        seen.add(s_did)
                        doc_ids.append(s_did)

        return SQLQueryResult(
            question=question,
            sql=validated_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            doc_ids=doc_ids,
            attempts=1,
            execution_ms=elapsed_ms,
        )

    def _generate_candidate_sql(
        self,
        question: str,
        *,
        prior_sql: str | None = None,
        prior_error: str | None = None,
    ) -> str:
        if self.llm_client is None:
            raise RuntimeError("TextToSQLEngine requires `llm_client` for natural-language ask().")
        prompt_parts = [f"Question: {question}"]
        if prior_error:
            if prior_sql:
                prompt_parts.append(f"Previous SQL failed:\n{prior_sql}")
            prompt_parts.append(
                f"Error:\n{prior_error}\n\n"
                "Fix the response so it returns valid JSON containing a safe PostgreSQL SELECT query."
            )
        prompt_parts.append('Respond with JSON: {"sql": "<SELECT query>"}')
        payload = self.llm_client.generate_json(
            "\n\n".join(prompt_parts),
            system_prompt=self.schema_prompt,
            response_model=_TextToSQLGenerated,
            temperature=0.0,
        )
        return payload.sql

    def ask(self, question: str, *, max_retries: int = 2) -> SQLQueryResult:
        """Generate SQL from `question`, retry on formatting/validation/DB error up to `max_retries`."""
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        if self.llm_client is None:
            raise RuntimeError("TextToSQLEngine requires `llm_client` for natural-language ask().")

        last_sql = ""
        last_error = ""
        total_attempts = 1 + max_retries

        for attempt in range(1, total_attempts + 1):
            try:
                candidate_sql = self._generate_candidate_sql(
                    question,
                    prior_sql=last_sql or None,
                    prior_error=last_error or None,
                )
                last_sql = _clean_sql_text(candidate_sql)
                result = self.execute_sql(last_sql, question=question)
                return result.model_copy(update={"attempts": attempt})
            except MissingAPIKeyError:
                raise
            except (LLMResponseFormatError, Exception) as exc:
                last_error = str(exc)

        return SQLQueryResult(
            question=question,
            sql=last_sql,
            columns=[],
            rows=[],
            row_count=0,
            truncated=False,
            doc_ids=[],
            attempts=total_attempts,
            execution_ms=0.0,
            error=last_error,
        )
