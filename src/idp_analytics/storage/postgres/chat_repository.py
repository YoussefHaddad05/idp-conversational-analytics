"""PostgreSQL / SQLite repository helpers for chat sessions and conversation turns."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from idp_analytics.schemas import ChartSpec, ChatMessageOut, ChatSessionOut
from idp_analytics.storage.postgres.database import get_session as _db_session
from idp_analytics.storage.postgres.models import ChatMessage, ChatSession


def _parse_uuid(value: str | UUID | None) -> UUID | None:
    if value is None:
        return None
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value).strip())
    except (ValueError, TypeError):
        return None


def _require_uuid(value: str | UUID | None) -> UUID:
    if value is None:
        return uuid4()
    if isinstance(value, UUID):
        return value
    return UUID(str(value).strip())


def _session_to_out(row: ChatSession, message_count: int) -> ChatSessionOut:
    return ChatSessionOut(
        session_id=str(row.session_id),
        title=row.title,
        created_at=row.created_at,
        updated_at=row.updated_at,
        message_count=message_count,
    )


def _message_to_out(row: ChatMessage) -> ChatMessageOut:
    chart: ChartSpec | None = None
    if row.chart_spec is not None:
        chart = (
            row.chart_spec
            if isinstance(row.chart_spec, ChartSpec)
            else ChartSpec.model_validate(row.chart_spec)
        )
    return ChatMessageOut(
        message_id=str(row.message_id),
        session_id=str(row.session_id),
        role=row.role,  # type: ignore[arg-type]
        content=row.content,
        routed_intent=row.routed_intent,  # type: ignore[arg-type]
        generated_sql=row.generated_sql,
        retrieved_doc_ids=[str(d) for d in (row.retrieved_doc_ids or [])],
        chart_spec=chart,
        created_at=row.created_at,
    )


def _count_session_messages(db: Session, session_uuid: UUID) -> int:
    return int(
        db.scalar(
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.session_id == session_uuid)
        )
        or 0
    )


class ChatRepository:
    """CRUD repository for persisting multi-turn analytics sessions and messages."""

    def __init__(self, engine: Engine | None = None) -> None:
        self._engine = engine

    def create_session(
        self,
        title: str | None = None,
        session_id: str | None = None,
    ) -> ChatSessionOut:
        """Create a new chat session (or return existing if `session_id` already exists)."""
        sid = _require_uuid(session_id)
        now = datetime.now(UTC)
        with _db_session(self._engine) as db:
            existing = db.get(ChatSession, sid)
            if existing is not None:
                return _session_to_out(existing, _count_session_messages(db, sid))
            row = ChatSession(
                session_id=sid,
                title=title.strip()[:256] if title and title.strip() else None,
                created_at=now,
                updated_at=now,
            )
            db.add(row)
            db.flush()
            db.refresh(row)
            return _session_to_out(row, 0)

    def get_session(self, session_id: str) -> ChatSessionOut | None:
        """Fetch one chat session summary by ID, or None if missing/invalid."""
        sid = _parse_uuid(session_id)
        if sid is None:
            return None
        with _db_session(self._engine) as db:
            row = db.get(ChatSession, sid)
            if row is None:
                return None
            return _session_to_out(row, _count_session_messages(db, sid))

    def list_sessions(self, limit: int = 50) -> list[ChatSessionOut]:
        """List recent chat sessions ordered newest-updated first."""
        with _db_session(self._engine) as db:
            stmt = (
                select(ChatSession, func.count(ChatMessage.message_id).label("msg_count"))
                .outerjoin(ChatMessage, ChatMessage.session_id == ChatSession.session_id)
                .group_by(ChatSession.session_id)
                .order_by(ChatSession.updated_at.desc(), ChatSession.created_at.desc())
                .limit(limit)
            )
            rows = db.execute(stmt).all()
            return [_session_to_out(sess, int(cnt or 0)) for sess, cnt in rows]

    def append_message(
        self,
        session_id: str,
        *,
        role: str,
        content: str,
        routed_intent: str | None = None,
        generated_sql: str | None = None,
        retrieved_doc_ids: list[str] | None = None,
        chart_spec: ChartSpec | dict[str, Any] | None = None,
    ) -> ChatMessageOut:
        """Append a conversation message and refresh session `updated_at` / auto-title."""
        sid = _require_uuid(session_id)
        now = datetime.now(UTC)
        serialized_chart: dict[str, Any] | None = None
        if isinstance(chart_spec, ChartSpec):
            serialized_chart = chart_spec.model_dump(mode="json")
        elif chart_spec is not None:
            serialized_chart = dict(chart_spec)

        with _db_session(self._engine) as db:
            sess = db.get(ChatSession, sid)
            if sess is None:
                raise KeyError(f"ChatSession '{session_id}' does not exist.")
            sess.updated_at = now
            if role == "user" and not sess.title:
                cleaned_title = " ".join(content.split()).strip()
                if cleaned_title:
                    sess.title = cleaned_title[:120]

            msg = ChatMessage(
                message_id=uuid4(),
                session_id=sid,
                role=role,
                content=content,
                routed_intent=routed_intent,
                generated_sql=generated_sql,
                retrieved_doc_ids=list(retrieved_doc_ids or []),
                chart_spec=serialized_chart,
                created_at=now,
            )
            db.add(msg)
            db.flush()
            db.refresh(msg)
            return _message_to_out(msg)

    def get_history(self, session_id: str, limit: int = 20) -> list[ChatMessageOut]:
        """Return the latest `limit` messages for `session_id` in chronological order."""
        sid = _parse_uuid(session_id)
        if sid is None or limit <= 0:
            return []
        with _db_session(self._engine) as db:
            stmt = (
                select(ChatMessage)
                .where(ChatMessage.session_id == sid)
                .order_by(ChatMessage.created_at.desc(), ChatMessage.message_id.desc())
                .limit(limit)
            )
            recent = list(db.scalars(stmt).all())
            recent.reverse()
            return [_message_to_out(msg) for msg in recent]

    def delete_session(self, session_id: str) -> bool:
        """Delete a chat session and cascade-delete its messages."""
        sid = _parse_uuid(session_id)
        if sid is None:
            return False
        with _db_session(self._engine) as db:
            sess = db.get(ChatSession, sid)
            if sess is None:
                return False
            db.delete(sess)
            db.flush()
            return True


def create_session(
    title: str | None = None,
    session_id: str | None = None,
    *,
    engine: Engine | None = None,
) -> ChatSessionOut:
    """Create a chat session using default or injected engine."""
    return ChatRepository(engine=engine).create_session(title=title, session_id=session_id)


def get_session(session_id: str, *, engine: Engine | None = None) -> ChatSessionOut | None:
    """Fetch a chat session by ID using default or injected engine."""
    return ChatRepository(engine=engine).get_session(session_id)


def list_sessions(limit: int = 50, *, engine: Engine | None = None) -> list[ChatSessionOut]:
    """List recent chat sessions using default or injected engine."""
    return ChatRepository(engine=engine).list_sessions(limit=limit)


def append_message(
    session_id: str,
    *,
    role: str,
    content: str,
    routed_intent: str | None = None,
    generated_sql: str | None = None,
    retrieved_doc_ids: list[str] | None = None,
    chart_spec: ChartSpec | dict[str, Any] | None = None,
    engine: Engine | None = None,
) -> ChatMessageOut:
    """Append a message to a chat session using default or injected engine."""
    return ChatRepository(engine=engine).append_message(
        session_id,
        role=role,
        content=content,
        routed_intent=routed_intent,
        generated_sql=generated_sql,
        retrieved_doc_ids=retrieved_doc_ids,
        chart_spec=chart_spec,
    )


def get_history(
    session_id: str,
    limit: int = 20,
    *,
    engine: Engine | None = None,
) -> list[ChatMessageOut]:
    """Fetch chronological message history for a session."""
    return ChatRepository(engine=engine).get_history(session_id, limit=limit)


def delete_session(session_id: str, *, engine: Engine | None = None) -> bool:
    """Delete a chat session by ID."""
    return ChatRepository(engine=engine).delete_session(session_id)
