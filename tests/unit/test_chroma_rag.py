"""Unit tests for ChromaDB chunking, embedding linkage, vector store, and RAG retrieval."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest

from idp_analytics.analytics.rag import RAGRetriever, build_citations, format_rag_context
from idp_analytics.schemas import ExtractedInvoice
from idp_analytics.storage.chroma import (
    ChromaVectorStore,
    chunk_document,
    sanitize_chroma_metadata,
)
from idp_analytics.storage.normalizer import normalize_receipt, receipt_id

VOCAB = (
    "coffee",
    "latte",
    "bakery",
    "espresso",
    "laptop",
    "hardware",
    "cable",
    "restaurant",
    "dinner",
    "pizza",
    "tax",
    "tip",
    "report",
    "quarter",
)


class FakeEmbedder:
    """Deterministic unit-norm keyword embedder for offline tests."""

    def __init__(self, model_name: str = "fake-minilm-v1") -> None:
        self.model_name = model_name
        self.calls: list[list[str]] = []

    def _encode(self, text: str) -> list[float]:
        tokens = re.findall(r"[a-z]+", text.lower())
        counts = [float(tokens.count(term)) for term in VOCAB]
        norm = math.sqrt(sum(v * v for v in counts))
        if norm == 0.0:
            return [1.0] + [0.0] * (len(VOCAB) - 1)
        return [v / norm for v in counts]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        return [self._encode(text) for text in batch]

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Query text must not be empty")
        return self._encode(text)


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    return 1.0 - (dot / (na * nb))


def _matches(meta: dict[str, Any], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    for key, condition in where.items():
        if key == "$and":
            if not all(_matches(meta, clause) for clause in condition):
                return False
        elif isinstance(condition, dict):
            value = meta.get(key)
            for op, target in condition.items():
                if op == "$in" and value not in target:
                    return False
                if op == "$gte" and (value is None or value < target):
                    return False
                if op == "$eq" and value != target:
                    return False
        elif meta.get(key) != condition:
            return False
    return True


class FakeCollection:
    """Minimal in-memory stand-in matching ChromaDB 1.0 collection calls."""

    def __init__(self, name: str, metadata: dict[str, Any] | None = None) -> None:
        self.name = name
        self.metadata = dict(metadata or {})
        self._records: dict[str, dict[str, Any]] = {}

    def count(self) -> int:
        return len(self._records)

    def upsert(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        for chunk_id, emb, doc, meta in zip(ids, embeddings, documents, metadatas, strict=True):
            self._records[chunk_id] = {
                "embedding": list(emb),
                "document": doc,
                "metadata": dict(meta),
            }

    def get(
        self,
        *,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        fields = set(include or [])
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for chunk_id, item in self._records.items():
            if _matches(item["metadata"], where):
                ids.append(chunk_id)
                if "documents" in fields:
                    documents.append(item["document"])
                if "metadatas" in fields:
                    metadatas.append(dict(item["metadata"]))
        out: dict[str, Any] = {"ids": ids}
        if "documents" in fields:
            out["documents"] = documents
        if "metadatas" in fields:
            out["metadatas"] = metadatas
        return out

    def delete(
        self,
        *,
        ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> None:
        if ids is not None:
            for chunk_id in ids:
                self._records.pop(chunk_id, None)
            return
        to_remove = [
            chunk_id
            for chunk_id, item in self._records.items()
            if _matches(item["metadata"], where)
        ]
        for chunk_id in to_remove:
            self._records.pop(chunk_id, None)

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        q = query_embeddings[0]
        scored = [
            (
                _cosine_distance(q, item["embedding"]),
                chunk_id,
                item["document"],
                dict(item["metadata"]),
            )
            for chunk_id, item in self._records.items()
            if _matches(item["metadata"], where)
        ]
        scored.sort(key=lambda row: (row[0], row[1]))
        top = scored[:n_results]
        return {
            "ids": [[row[1] for row in top]],
            "documents": [[row[2] for row in top]],
            "metadatas": [[row[3] for row in top]],
            "distances": [[row[0] for row in top]],
        }


class FakeChromaClient:
    def __init__(self) -> None:
        self.collections: dict[str, FakeCollection] = {}

    def get_or_create_collection(
        self,
        *,
        name: str,
        embedding_function: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> FakeCollection:
        del embedding_function
        if name not in self.collections:
            self.collections[name] = FakeCollection(name=name, metadata=metadata)
        return self.collections[name]


def _make_receipt(
    sample_id: str,
    store: str,
    item: str,
    total: str,
    day: str = "2026-03-10",
):
    return normalize_receipt(
        sample_id,
        [store, day, item, total],
        ["B-STORE_NAME", "B-DATE", "B-PROD_ITEM", "B-TOTAL"],
        confidences=[0.98, 0.98, 0.98, 0.98],
    )


def test_sanitize_metadata_and_single_chunk_receipt():
    doc_uuid = UUID("12345678-1234-5678-1234-567812345678")
    cleaned = sanitize_chroma_metadata(
        {
            "doc_id": doc_uuid,
            "total": Decimal("18.50"),
            "invoice_date": date(2026, 3, 10),
            "needs_review": False,
            "missing": None,
        }
    )
    assert cleaned == {
        "doc_id": str(doc_uuid),
        "total": 18.5,
        "invoice_date": "2026-03-10",
        "needs_review": False,
    }

    receipt = _make_receipt("r_coffee", "BeanHouse", "coffee", "$12.50")
    chunks = chunk_document(receipt)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == f"{receipt.doc_id}:0"
    assert chunks[0].doc_id == receipt.doc_id == receipt_id("r_coffee")
    assert chunks[0].metadata["seller_name"] == "BeanHouse"
    assert chunks[0].metadata["total_amount"] == 12.5
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["chunk_count"] == 1


def test_report_chunking_with_overlap_and_stale_cleanup():
    words = [f"word{i}" for i in range(25)]
    report = ExtractedInvoice(
        doc_id=UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
        filename="q1_report.pdf",
        doc_type="report",
        seller_name="Acme Corp",
        total_amount=Decimal("250.00"),
        raw_text=" ".join(words),
    )
    client = FakeChromaClient()
    store = ChromaVectorStore(client=client, embedder=FakeEmbedder())
    chunk_ids = store.index_document(report, chunk_size=12, chunk_overlap=4)
    assert len(chunk_ids) > 1
    stored = store.get_document_chunks(str(report.doc_id))
    assert [c.metadata["chunk_index"] for c in stored] == list(range(len(chunk_ids)))
    assert all(c.metadata["chunk_count"] == len(chunk_ids) for c in stored)

    shorter = report.model_copy(update={"raw_text": "short report summary"})
    new_ids = store.index_document(shorter, chunk_size=50, chunk_overlap=5)
    assert new_ids == [f"{report.doc_id}:0"]
    assert store.count() == 1


def test_embedding_model_mismatch_raises():
    client = FakeChromaClient()
    ChromaVectorStore(client=client, embedder=FakeEmbedder("model-a"))
    with pytest.raises(ValueError, match="embedding model"):
        ChromaVectorStore(client=client, embedder=FakeEmbedder("model-b"))


def test_vector_store_filtering_upsert_and_delete():
    client = FakeChromaClient()
    store = ChromaVectorStore(client=client, embedder=FakeEmbedder())
    assert store.search("coffee") == []

    r1 = _make_receipt("r1", "RoastCafe", "espresso", "$6.50")
    r2 = _make_receipt("r2", "TechShop", "laptop", "$950.00")
    r3 = _make_receipt("r3", "PizzaHub", "pizza", "$24.00")
    store.index_documents([r1, r2, r3])
    assert store.count() == 3

    # Empty SQL filter must return no results instead of searching all docs.
    assert store.search("coffee", doc_ids=[]) == []

    top = store.search("espresso coffee", top_k=2)
    assert top[0].doc_id == r1.doc_id
    assert top[0].score is not None and top[0].score > 0.5

    filtered = store.search(
        "coffee",
        doc_ids=[r2.doc_id, r3.doc_id],
        where={"total_amount": {"$gte": 100.0}},
    )
    assert [hit.doc_id for hit in filtered] == [r2.doc_id]

    store.delete_document(r2.doc_id)
    assert store.count() == 2
    assert store.get_document_chunks(r2.doc_id) == []


def test_rag_retriever_context_citations_and_generator():
    client = FakeChromaClient()
    store = ChromaVectorStore(client=client, embedder=FakeEmbedder())
    r1 = _make_receipt("r1", "RoastCafe", "coffee latte", "$8.50")
    r2 = _make_receipt("r2", "TechShop", "laptop cable", "$45.00")
    store.index_documents([r1, r2])

    seen: list[tuple[str, str]] = []

    def fake_llm(query: str, context: str) -> str:
        seen.append((query, context))
        return f"Answered from {len(context.splitlines())} lines"

    rag = RAGRetriever(store, generator=fake_llm)
    result = rag.answer("What coffee did I buy?", top_k=2, min_score=0.5)
    assert result.doc_ids == [r1.doc_id]
    assert result.answer is not None and result.answer.startswith("Answered from")
    assert r1.doc_id in result.context
    assert "RoastCafe" in result.context
    assert len(result.citations) == 1
    assert result.citations[0]["total_amount"] == 8.5
    assert seen and seen[0][0] == "What coffee did I buy?"

    # Duplicate doc chunks collapse into one citation keeping best score.
    dup = [
        result.chunks[0].model_copy(update={"chunk_id": f"{r1.doc_id}:0", "score": 0.4}),
        result.chunks[0].model_copy(update={"chunk_id": f"{r1.doc_id}:1", "score": 0.9}),
    ]
    citations = build_citations(dup)
    assert len(citations) == 1
    assert citations[0]["chunk_id"] == f"{r1.doc_id}:1"
    assert citations[0]["score"] == 0.9
    assert format_rag_context([]) == ""


def test_persistent_chromadb_reopen(tmp_path):
    chromadb = pytest.importorskip("chromadb")
    persist_dir = tmp_path / "chroma_store"
    embedder = FakeEmbedder()
    r1 = _make_receipt("persist_1", "BeanHouse", "espresso coffee", "$7.00")

    client_a = chromadb.PersistentClient(path=str(persist_dir))
    store_a = ChromaVectorStore(client=client_a, embedder=embedder)
    store_a.index_document(r1)
    assert store_a.count() == 1

    client_b = chromadb.PersistentClient(path=str(persist_dir))
    store_b = ChromaVectorStore(client=client_b, embedder=embedder)
    assert store_b.count() == 1
    hits = RAGRetriever(store_b).retrieve("coffee", top_k=1)
    assert len(hits) == 1
    assert hits[0].doc_id == r1.doc_id
    assert hits[0].metadata["seller_name"] == "BeanHouse"
