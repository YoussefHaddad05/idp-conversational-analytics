"""Persistent and HTTP ChromaDB vector store linked by PostgreSQL doc_id."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from idp_analytics.config import Settings, get_settings, resolve_path
from idp_analytics.schemas import ExtractedInvoice
from idp_analytics.storage.chroma.chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DocumentChunk,
    MetadataValue,
    chunk_document,
)
from idp_analytics.storage.chroma.embeddings import Embedder, create_default_embedder
from idp_analytics.storage.normalizer import NormalizedReceipt


class RetrievedChunk(BaseModel):
    """Single vector search result returned by ChromaVectorStore."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, MetadataValue]
    distance: float | None = None
    score: float | None = None


def _build_where_filter(
    *,
    doc_ids: Sequence[str] | None = None,
    where: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    if doc_ids is not None:
        unique_ids = list(dict.fromkeys(str(doc_id) for doc_id in doc_ids if str(doc_id).strip()))
        if not unique_ids:
            return None
        if len(unique_ids) == 1:
            clauses.append({"doc_id": unique_ids[0]})
        else:
            clauses.append({"doc_id": {"$in": unique_ids}})
    if where:
        clauses.append(where)
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _cosine_score(distance: float | None) -> float | None:
    if distance is None:
        return None
    return 1.0 - float(distance)


class ChromaVectorStore:
    """Manage document chunk embeddings and filtered retrieval in ChromaDB."""

    def __init__(
        self,
        *,
        client: Any,
        collection_name: str = "documents_chunks",
        embedder: Embedder | None = None,
        distance_space: Literal["cosine", "l2", "ip"] = "cosine",
    ) -> None:
        if not collection_name.strip():
            raise ValueError("collection_name must not be empty")
        self.client = client
        self.collection_name = collection_name
        self.embedder: Embedder = embedder or create_default_embedder()
        self.distance_space = distance_space
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            metadata={
                "hnsw:space": distance_space,
                "embedding_model": self.embedder.model_name,
            },
        )
        existing_meta = getattr(self.collection, "metadata", None) or {}
        existing_model = existing_meta.get("embedding_model")
        if existing_model and existing_model != self.embedder.model_name:
            raise ValueError(
                f"Collection '{collection_name}' uses embedding model '{existing_model}', "
                f"but store was initialized with '{self.embedder.model_name}'"
            )

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        mode: Literal["persistent", "http"] = "persistent",
        persist_dir: str | Path | None = None,
        collection_name: str | None = None,
        embedder: Embedder | None = None,
        distance_space: Literal["cosine", "l2", "ip"] = "cosine",
    ) -> ChromaVectorStore:
        """Construct a ChromaVectorStore backed by local disk persistence or Chroma HTTP server."""
        import chromadb

        cfg = settings or get_settings()
        if mode == "persistent":
            target = resolve_path(persist_dir or cfg.chroma_persist_dir)
            target.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(target))
        elif mode == "http":
            client = chromadb.HttpClient(host=cfg.chroma_host, port=cfg.chroma_port)
        else:
            raise ValueError(f"Unsupported ChromaDB client mode: {mode!r}")
        return cls(
            client=client,
            collection_name=collection_name or cfg.chroma_collection,
            embedder=embedder,
            distance_space=distance_space,
        )

    def count(self) -> int:
        """Return total indexed chunk count."""
        return int(self.collection.count())

    def _delete_stale_chunks(self, doc_id: str, keep_ids: set[str]) -> None:
        existing = self.collection.get(where={"doc_id": doc_id}, include=[])
        existing_ids = list(existing.get("ids") or [])
        stale_ids = [chunk_id for chunk_id in existing_ids if chunk_id not in keep_ids]
        if stale_ids:
            self.collection.delete(ids=stale_ids)

    def index_document(
        self,
        record: NormalizedReceipt | ExtractedInvoice,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        force_chunk: bool = False,
    ) -> list[str]:
        """Chunk, embed, and idempotently upsert a single document into ChromaDB."""
        return self.index_documents(
            [record],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            force_chunk=force_chunk,
        )

    def index_documents(
        self,
        records: Sequence[NormalizedReceipt | ExtractedInvoice],
        *,
        batch_size: int = 64,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        force_chunk: bool = False,
    ) -> list[str]:
        """Chunk, batch-embed, and idempotently upsert documents into ChromaDB."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not records:
            return []

        # Keep the latest record when the same doc_id appears multiple times in a batch.
        latest_by_doc: dict[str, NormalizedReceipt | ExtractedInvoice] = {}
        for record in records:
            latest_by_doc[str(record.doc_id)] = record

        all_chunks: list[DocumentChunk] = []
        keep_by_doc: dict[str, set[str]] = {}
        for doc_id, record in latest_by_doc.items():
            chunks = chunk_document(
                record,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                force_chunk=force_chunk,
            )
            keep_by_doc[doc_id] = {chunk.chunk_id for chunk in chunks}
            all_chunks.extend(chunks)

        for start in range(0, len(all_chunks), batch_size):
            batch = all_chunks[start : start + batch_size]
            texts = [chunk.text for chunk in batch]
            embeddings = self.embedder.embed_documents(texts)
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=embeddings,
                documents=texts,
                metadatas=[chunk.metadata for chunk in batch],
            )

        for doc_id, keep_ids in keep_by_doc.items():
            self._delete_stale_chunks(doc_id, keep_ids)

        return [chunk.chunk_id for chunk in all_chunks]

    def delete_document(self, doc_id: str) -> None:
        """Delete all chunks belonging to a PostgreSQL doc_id."""
        key = str(doc_id).strip()
        if not key:
            raise ValueError("doc_id must not be empty")
        self.collection.delete(where={"doc_id": key})

    def get_document_chunks(self, doc_id: str) -> list[RetrievedChunk]:
        """Fetch stored chunks for a single document ordered by chunk_index."""
        key = str(doc_id).strip()
        if not key:
            raise ValueError("doc_id must not be empty")
        result = self.collection.get(
            where={"doc_id": key},
            include=["documents", "metadatas"],
        )
        ids = list(result.get("ids") or [])
        documents = list(result.get("documents") or [])
        metadatas = list(result.get("metadatas") or [])
        chunks = [
            RetrievedChunk(
                chunk_id=chunk_id,
                doc_id=str(meta.get("doc_id", key)),
                text=doc_text or "",
                metadata=dict(meta),
            )
            for chunk_id, doc_text, meta in zip(ids, documents, metadatas, strict=True)
        ]
        chunks.sort(key=lambda item: int(item.metadata.get("chunk_index", 0)))
        return chunks

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_ids: Sequence[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Run semantic similarity search with optional doc_id and metadata filtering."""
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if doc_ids is not None and not any(str(doc_id).strip() for doc_id in doc_ids):
            return []

        total = self.count()
        if total == 0:
            return []

        query_embedding = self.embedder.embed_query(query)
        where_filter = _build_where_filter(doc_ids=doc_ids, where=where)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter is not None:
            query_kwargs["where"] = where_filter

        raw = self.collection.query(**query_kwargs)
        ids = (raw.get("ids") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances_outer = raw.get("distances")
        distances = distances_outer[0] if distances_outer else [None] * len(ids)

        hits: list[RetrievedChunk] = []
        for chunk_id, doc_text, meta, distance in zip(
            ids, documents, metadatas, distances, strict=True
        ):
            metadata = dict(meta or {})
            dist_val = float(distance) if distance is not None else None
            score = _cosine_score(dist_val) if self.distance_space == "cosine" else None
            hits.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_id=str(metadata.get("doc_id", chunk_id.split(":", 1)[0])),
                    text=doc_text or "",
                    metadata=metadata,
                    distance=dist_val,
                    score=score,
                )
            )
        return hits
