"""Conversational analytics chat and persistent session endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict

from idp_analytics.api.deps import (
    ContainerDep,
    ResourceNotFoundError,
    parse_uuid_or_raise,
)
from idp_analytics.schemas import ChatMessageOut, ChatRequest, ChatResponse, ChatSessionOut

router = APIRouter(prefix="/api/chat", tags=["chat"])


class CreateSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    session_id: str | None = None


class SessionDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session: ChatSessionOut
    messages: list[ChatMessageOut]


@router.post("", response_model=ChatResponse)
def ask_chat(
    req: ChatRequest,
    container: ContainerDep,
) -> ChatResponse:
    """Route a conversational analytics query across SQL, ChromaDB RAG, or hybrid tracks."""
    return container.pipeline.ask(req)


@router.get("/sessions", response_model=list[ChatSessionOut])
def list_sessions(
    container: ContainerDep,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[ChatSessionOut]:
    """List recent persistent conversational analytics sessions."""
    return container.chat_repo.list_sessions(limit=limit)


@router.post("/sessions", response_model=ChatSessionOut, status_code=201)
def create_session(
    container: ContainerDep,
    payload: CreateSessionRequest | None = None,
) -> ChatSessionOut:
    """Create a new chat session (or return existing when `session_id` already exists)."""
    sid = None
    title = None
    if payload is not None:
        title = payload.title
        if payload.session_id is not None:
            sid = parse_uuid_or_raise(payload.session_id, "session_id")
    return container.chat_repo.create_session(title=title, session_id=sid)


@router.get("/sessions/{session_id}", response_model=SessionDetailResponse)
def get_session_detail(
    session_id: str,
    container: ContainerDep,
    limit: int = Query(default=100, ge=1, le=500),
) -> SessionDetailResponse:
    """Retrieve a chat session summary along with its persisted message history."""
    canonical_id = parse_uuid_or_raise(session_id, "session_id")
    sess = container.chat_repo.get_session(canonical_id)
    if sess is None:
        raise ResourceNotFoundError(f"Chat session '{canonical_id}' not found.")
    messages = container.chat_repo.get_history(canonical_id, limit=limit)
    return SessionDetailResponse(session=sess, messages=messages)


@router.delete("/sessions/{session_id}")
def delete_session(
    session_id: str,
    container: ContainerDep,
) -> dict[str, Any]:
    """Delete a persisted chat session and all of its messages."""
    canonical_id = parse_uuid_or_raise(session_id, "session_id")
    deleted = container.chat_repo.delete_session(canonical_id)
    if not deleted:
        raise ResourceNotFoundError(f"Chat session '{canonical_id}' not found.")
    return {"deleted": True, "session_id": canonical_id}
