"""Database engine, session helpers, and idempotent schema upgrades."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from idp_analytics.config import get_settings
from idp_analytics.storage.postgres.models import Base

_POSTGRES_DOCUMENT_MIGRATIONS: tuple[str, ...] = (
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS sample_id VARCHAR(128)",
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS split VARCHAR(32)",
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS source_model VARCHAR(64)",
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS verification_status VARCHAR(16) NOT NULL DEFAULT 'UNVERIFIED'",
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS ocr_recheck VARCHAR(16) NOT NULL DEFAULT 'NOT_REQUIRED'",
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS anomaly_flags JSONB NOT NULL DEFAULT '[]'::jsonb",
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS corrections JSONB NOT NULL DEFAULT '[]'::jsonb",
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS field_confidences JSONB NOT NULL DEFAULT '{}'::jsonb",
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS original_spans JSONB NOT NULL DEFAULT '[]'::jsonb",
    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS candidates JSONB NOT NULL DEFAULT '[]'::jsonb",
)

_POSTGRES_INVOICE_MIGRATIONS: tuple[str, ...] = (
    "ALTER TABLE invoices ADD COLUMN IF NOT EXISTS estimated_total NUMERIC(12, 2)",
    "ALTER TABLE invoices ADD COLUMN IF NOT EXISTS line_items_sum NUMERIC(12, 2)",
    "ALTER TABLE invoices ADD COLUMN IF NOT EXISTS reconciliation_diff NUMERIC(12, 2)",
    "ALTER TABLE invoices ADD COLUMN IF NOT EXISTS math_reconciled BOOLEAN",
)

_POSTGRES_INDEX_MIGRATIONS: tuple[str, ...] = (
    "CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_sample_id ON documents(sample_id) WHERE sample_id IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_documents_sample_id ON documents(sample_id)",
    "CREATE INDEX IF NOT EXISTS idx_documents_split ON documents(split)",
    "CREATE INDEX IF NOT EXISTS idx_documents_verification_status ON documents(verification_status)",
    "CREATE INDEX IF NOT EXISTS idx_invoices_math_reconciled ON invoices(math_reconciled)",
    "CREATE INDEX IF NOT EXISTS idx_invoices_total_amount ON invoices(total_amount)",
)


def _resolve_db_url(url: str | None, env_var: str, fallback: str) -> str:
    if url:
        return url
    load_dotenv(override=False)
    env_val = os.getenv(env_var)
    return env_val if env_val else fallback


def _attach_sqlite_fk_pragma(engine: Engine) -> None:
    if engine.dialect.name != "sqlite":
        return

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_conn: Any, _: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def get_engine(url: str | None = None, *, echo: bool = False, **kwargs: Any) -> Engine:
    """Create a read/write SQLAlchemy engine from `url`, `.env`, or Settings."""
    resolved = _resolve_db_url(url, "DATABASE_URL", get_settings().database_url)
    engine_kwargs: dict[str, Any] = {"echo": echo, "future": True, **kwargs}
    if not resolved.startswith("sqlite"):
        engine_kwargs.setdefault("pool_pre_ping", True)
    engine = create_engine(resolved, **engine_kwargs)
    _attach_sqlite_fk_pragma(engine)
    return engine


def get_readonly_engine(url: str | None = None, *, echo: bool = False, **kwargs: Any) -> Engine:
    """Create a read-only SQLAlchemy engine for guarded analytical queries."""
    resolved = _resolve_db_url(
        url,
        "DATABASE_READONLY_URL",
        get_settings().database_readonly_url,
    )
    engine_kwargs: dict[str, Any] = {"echo": echo, "future": True, **kwargs}
    if not resolved.startswith("sqlite"):
        engine_kwargs.setdefault("pool_pre_ping", True)
    engine = create_engine(resolved, **engine_kwargs)
    _attach_sqlite_fk_pragma(engine)
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured SQLAlchemy 2.0 sessionmaker bound to `engine`."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@contextmanager
def get_session(engine: Engine | None = None) -> Iterator[Session]:
    """Provide a transactional SQLAlchemy Session scope that commits or rolls back cleanly."""
    owns_engine = engine is None
    active_engine = engine or get_engine()
    factory = create_session_factory(active_engine)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
        if owns_engine:
            active_engine.dispose()


def ensure_schema(engine: Engine) -> None:
    """Create missing tables and idempotently add new columns/indexes on existing volumes."""
    Base.metadata.create_all(engine)
    if engine.dialect.name != "postgresql":
        return

    with engine.begin() as conn:
        for stmt in (
            *_POSTGRES_DOCUMENT_MIGRATIONS,
            *_POSTGRES_INVOICE_MIGRATIONS,
            *_POSTGRES_INDEX_MIGRATIONS,
        ):
            conn.execute(text(stmt))


def init_db(engine: Engine | None = None) -> Engine:
    """Initialize and migrate the database schema, returning the active Engine."""
    active_engine = engine or get_engine()
    ensure_schema(active_engine)
    return active_engine
