"""FastAPI dependency container and shared PostgreSQL, ChromaDB, ingestion, and chat state."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, Request
from sqlalchemy import Engine

from idp_analytics.analytics.llm_client import create_llm_client
from idp_analytics.analytics.pipeline import ConversationalAnalyticsPipeline
from idp_analytics.analytics.rag import RAGRetriever
from idp_analytics.analytics.router import QueryRouter
from idp_analytics.analytics.summarizer import ResponseSummarizer
from idp_analytics.analytics.text_to_sql import TextToSQLEngine
from idp_analytics.config import Settings, get_settings
from idp_analytics.ingestion.service import DocumentIngestionService
from idp_analytics.storage.chroma.store import ChromaVectorStore
from idp_analytics.storage.postgres.chat_repository import ChatRepository
from idp_analytics.storage.postgres.database import get_engine
from idp_analytics.storage.postgres.document_repository import DocumentRepository

logger = logging.getLogger(__name__)


class InvalidUUIDError(ValueError):
    """Raised when a path parameter fails UUID validation."""


class ResourceNotFoundError(LookupError):
    """Raised when a requested document, image, or chat session does not exist."""


def parse_uuid_or_raise(value: str, label: str = "id") -> str:
    """Validate UUID syntax cleanly and return canonical string representation."""
    try:
        return str(UUID(str(value).strip()))
    except (ValueError, TypeError) as exc:
        raise InvalidUUIDError(f"Invalid UUID for {label}: '{value}'") from exc


@dataclass
class AppContainer:
    """Lifecycle-managed dependencies shared across FastAPI routers."""

    settings: Settings
    rw_engine: Engine
    ro_engine: Engine
    vector_store: ChromaVectorStore | Any | None
    chat_repo: ChatRepository
    doc_repo: DocumentRepository
    pipeline: ConversationalAnalyticsPipeline
    ingestion_service: DocumentIngestionService
    owns_engines: bool = True
    extra_engines: list[Engine] = field(default_factory=list)

    def close(self) -> None:
        """Dispose pooled SQLAlchemy engines cleanly on FastAPI shutdown."""
        if not self.owns_engines:
            return
        seen: set[int] = set()
        for eng in (self.rw_engine, self.ro_engine, *self.extra_engines):
            if eng is not None and id(eng) not in seen:
                seen.add(id(eng))
                eng.dispose()


def build_container(
    settings: Settings | None = None,
    *,
    chroma_mode: str = "persistent",
) -> AppContainer:
    """Construct pooled PostgreSQL engines, persistent ChromaDB, pipeline, and ingestion service."""
    cfg = settings or get_settings()
    rw_engine = get_engine(cfg.database_url)
    ro_engine = get_engine(cfg.database_readonly_url)

    vector_store: ChromaVectorStore | None = None
    try:
        vector_store = ChromaVectorStore.from_settings(cfg, mode=chroma_mode)  # type: ignore[arg-type]
    except Exception as exc:  # pragma: no cover - defensive runtime startup fallback
        logger.warning("ChromaDB unavailable during startup (%s: %s).", type(exc).__name__, exc)

    llm_client = create_llm_client(cfg)
    rag_retriever = (
        RAGRetriever(vector_store, generator=llm_client.as_rag_generator())
        if vector_store is not None
        else None
    )
    chat_repo = ChatRepository(engine=rw_engine)
    doc_repo = DocumentRepository(engine=rw_engine, ro_engine=ro_engine)
    sql_engine = TextToSQLEngine(llm_client=llm_client, engine=ro_engine)
    pipeline = ConversationalAnalyticsPipeline(
        llm_client=llm_client,
        sql_engine=sql_engine,
        rag_retriever=rag_retriever,
        router=QueryRouter(llm_client=llm_client),
        summarizer=ResponseSummarizer(llm_client=llm_client),
        chat_repo=chat_repo,
        persist_chat=True,
    )
    ingestion_service = DocumentIngestionService(
        rw_engine=rw_engine,
        vector_store=vector_store,
        settings=cfg,
    )
    return AppContainer(
        settings=cfg,
        rw_engine=rw_engine,
        ro_engine=ro_engine,
        vector_store=vector_store,
        chat_repo=chat_repo,
        doc_repo=doc_repo,
        pipeline=pipeline,
        ingestion_service=ingestion_service,
        owns_engines=True,
    )


def get_container(request: Request) -> AppContainer:
    """Fetch the active AppContainer attached to FastAPI application state."""
    return request.app.state.container


ContainerDep = Annotated[AppContainer, Depends(get_container)]
