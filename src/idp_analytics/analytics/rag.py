"""RAG retrieval over ChromaDB with citation tracking and optional LLM synthesis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from idp_analytics.storage.chroma.store import ChromaVectorStore, RetrievedChunk


class RAGResult(BaseModel):
    """Structured output returned by RAGRetriever."""

    model_config = ConfigDict(extra="forbid")

    query: str
    answer: str | None = None
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    context: str = ""
    citations: list[dict[str, Any]] = Field(default_factory=list)


def format_rag_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks into a grounded prompt context block with source headers."""
    if not chunks:
        return ""

    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        details = [f"doc_id={chunk.doc_id}"]
        for key, label in (
            ("seller_name", "seller"),
            ("invoice_date", "date"),
            ("total_amount", "total"),
            ("currency", "currency"),
        ):
            value = meta.get(key)
            if value is not None:
                details.append(f"{label}={value}")
        if chunk.score is not None:
            details.append(f"score={chunk.score:.4f}")
        header = f"[Source {idx} | " + " | ".join(details) + "]"
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def build_citations(chunks: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
    """Build deduplicated document citations preserving retrieval order and best score."""
    by_doc: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        existing = by_doc.get(chunk.doc_id)
        if existing is not None:
            if chunk.score is not None and (
                existing["score"] is None or chunk.score > existing["score"]
            ):
                existing["score"] = chunk.score
                existing["chunk_id"] = chunk.chunk_id
            continue
        meta = chunk.metadata
        by_doc[chunk.doc_id] = {
            "doc_id": chunk.doc_id,
            "chunk_id": chunk.chunk_id,
            "seller_name": meta.get("seller_name"),
            "invoice_date": meta.get("invoice_date"),
            "total_amount": meta.get("total_amount"),
            "currency": meta.get("currency"),
            "score": chunk.score,
        }
    return list(by_doc.values())


class RAGRetriever:
    """Retrieve grounded receipt context from ChromaVectorStore for semantic/hybrid QA."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        *,
        generator: Callable[[str, str], str] | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.generator = generator

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_ids: Sequence[str] | None = None,
        where: dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant document chunks from ChromaDB, optionally filtered by doc_ids."""
        hits = self.vector_store.search(
            query,
            top_k=top_k,
            doc_ids=doc_ids,
            where=where,
        )
        if min_score is None:
            return hits
        return [hit for hit in hits if hit.score is not None and hit.score >= min_score]

    def answer(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_ids: Sequence[str] | None = None,
        where: dict[str, Any] | None = None,
        min_score: float | None = None,
    ) -> RAGResult:
        """Retrieve context and optionally synthesize a grounded answer via generator(query, context)."""
        chunks = self.retrieve(
            query,
            top_k=top_k,
            doc_ids=doc_ids,
            where=where,
            min_score=min_score,
        )
        context = format_rag_context(chunks)
        citations = build_citations(chunks)
        doc_id_list = [entry["doc_id"] for entry in citations]
        generated = self.generator(query, context) if self.generator is not None else None
        return RAGResult(
            query=query,
            answer=generated,
            chunks=chunks,
            doc_ids=doc_id_list,
            context=context,
            citations=citations,
        )
