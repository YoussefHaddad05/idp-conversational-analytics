"""Offline FastAPI, ingestion, NER, document repository, and review unit tests."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from idp_analytics.analytics.llm_client import BaseLLMClient, MissingAPIKeyError
from idp_analytics.analytics.pipeline import ConversationalAnalyticsPipeline
from idp_analytics.analytics.rag import RAGRetriever
from idp_analytics.analytics.router import QueryRouter
from idp_analytics.analytics.summarizer import ResponseSummarizer
from idp_analytics.analytics.text_to_sql import TextToSQLEngine
from idp_analytics.api.app import create_app
from idp_analytics.api.deps import AppContainer
from idp_analytics.config import Settings
from idp_analytics.ingestion.ner_runner import LocalNERRunner, list_available_models
from idp_analytics.ingestion.ocr_adapter import OCRAdapter, OCRUnavailableError
from idp_analytics.ingestion.service import DocumentIngestionService
from idp_analytics.storage.chroma.store import RetrievedChunk
from idp_analytics.storage.normalizer import NormalizedReceipt, normalize_receipt
from idp_analytics.storage.postgres.chat_repository import ChatRepository
from idp_analytics.storage.postgres.document_repository import (
    DocumentRepository,
    _resolve_safe_image_path,
)
from idp_analytics.storage.postgres.models import Base
from idp_analytics.storage.postgres.repository import upsert_receipt


class _FakeLLM(BaseLLMClient):
    provider = "mock"
    model = "mock-1"

    def __init__(self, responses: list[Any] | None = None, *, raise_missing_key: bool = False):
        self._responses = list(responses or [])
        self._raise_missing_key = raise_missing_key

    def _generate_text_raw(self, prompt: str, **_: Any) -> str:
        if self._raise_missing_key:
            raise MissingAPIKeyError("LLM_API_KEY missing in test")
        if not self._responses:
            return "No response queued."
        val = self._responses.pop(0)
        return val if isinstance(val, str) else str(val)

    def _generate_json_raw(self, prompt: str, **_: Any) -> str:
        import json

        if self._raise_missing_key:
            raise MissingAPIKeyError("LLM_API_KEY missing in test")
        if not self._responses:
            return "{}"
        val = self._responses.pop(0)
        return val if isinstance(val, str) else json.dumps(val)


@dataclass
class _FakeVectorStore:
    indexed: list[Any] = field(default_factory=list)
    docs: dict[str, RetrievedChunk] = field(default_factory=dict)

    def count(self) -> int:
        return len(self.docs)

    def index_document(self, record: Any, **_: Any) -> list[str]:
        self.indexed.append(record)
        did = str(record.doc_id)
        self.docs[did] = RetrievedChunk(
            chunk_id=f"{did}:0",
            doc_id=did,
            text=record.raw_text or "receipt",
            metadata={"doc_id": did, "seller_name": record.seller_name or ""},
            distance=0.1,
            score=0.9,
        )
        return [f"{did}:0"]

    def index_documents(self, records: Any, **_: Any) -> list[str]:
        ids: list[str] = []
        for rec in records:
            ids.extend(self.index_document(rec))
        return ids

    def delete_document(self, doc_id: str) -> None:
        self.docs.pop(str(doc_id), None)

    def search(
        self,
        query: str,  # noqa: ARG002
        *,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
        where: dict[str, Any] | None = None,  # noqa: ARG002
    ) -> list[RetrievedChunk]:
        items = list(self.docs.values())
        if doc_ids is not None:
            allowed = set(doc_ids)
            items = [it for it in items if it.doc_id in allowed]
        return items[:top_k]


class _FakeNERRunner:
    def predict_tags(
        self,
        model_name: str | None,  # noqa: ARG002
        tokens: list[str],
        bboxes: list[list[int]] | None = None,  # noqa: ARG002
        **_: Any,
    ) -> list[str]:
        tags = ["O"] * len(tokens)
        for i, tok in enumerate(tokens):
            if i == 0:
                tags[i] = "B-STORE_NAME"
            elif tok.startswith("$") and i == len(tokens) - 1:
                tags[i] = "B-TOTAL"
            elif tok == "2020-05-01":
                tags[i] = "B-DATE"
        return tags


def _make_pdf_bytes(*, digital: bool = True) -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=400, height=600)
    if digital:
        page.insert_text((40, 60), "CoffeeHouse", fontsize=14)
        page.insert_text((40, 90), "2020-05-01", fontsize=12)
        page.insert_text((40, 140), "Total", fontsize=12)
        page.insert_text((250, 140), "$12.50", fontsize=12)
    else:
        img = Image.new("RGB", (200, 100), color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        page.insert_image(fitz.Rect(20, 20, 220, 120), stream=buf.getvalue())
    out = doc.tobytes()
    doc.close()
    return out


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (240, 120), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_test_app(
    tmp_path: Path,
    *,
    ocr_adapter: OCRAdapter | None = None,
    llm_client: BaseLLMClient | None = None,
    ner_runner: Any | None = None,
) -> tuple[TestClient, AppContainer, str]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)

    store = _FakeVectorStore()
    r1 = normalize_receipt(
        "SEED_001",
        ["CafeLuna", "2019-06-15", "SUBTOTAL", "10.00", "TAX", "1.00", "TOTAL", "15.00"],
        ["B-STORE_NAME", "B-DATE", "O", "B-SUBTOTAL", "O", "B-TAX", "O", "B-TOTAL"],
        source="wildreceipt",
        filename="image_files/nonexistent.jpeg",
    )
    r2 = normalize_receipt(
        "SEED_002",
        ["Walmart", "2020-01-10", "TOTAL", "$25.00"],
        ["B-STORE_NAME", "B-DATE", "O", "B-TOTAL"],
        source="wildreceipt",
        filename="../../etc/passwd",
    )

    from idp_analytics.storage.postgres.database import get_session

    with get_session(engine) as session:
        upsert_receipt(session, r1, split="train")
        upsert_receipt(session, r2, split="test")
    store.index_documents([r1, r2])

    eff_llm = llm_client or _FakeLLM(
        [
            {
                "intent": "analytical",
                "confidence": 0.99,
                "reasoning": "Count docs",
                "requires_chart": False,
                "sql_subquery_hint": "Count documents",
                "semantic_subquery_hint": None,
            },
            {"sql": "SELECT COUNT(*) AS doc_count FROM documents"},
            "There are 2 documents.",
        ]
    )
    chat_repo = ChatRepository(engine=engine)
    doc_repo = DocumentRepository(engine=engine, ro_engine=engine)
    pipeline = ConversationalAnalyticsPipeline(
        llm_client=eff_llm,
        sql_engine=TextToSQLEngine(llm_client=eff_llm, engine=engine),
        rag_retriever=RAGRetriever(store, generator=eff_llm.as_rag_generator()),
        router=QueryRouter(llm_client=eff_llm),
        summarizer=ResponseSummarizer(llm_client=eff_llm),
        chat_repo=chat_repo,
        persist_chat=True,
    )
    ingestion_service = DocumentIngestionService(
        rw_engine=engine,
        vector_store=store,
        ocr_adapter=ocr_adapter
        or OCRAdapter(
            custom_runner=lambda _: [
                ("MockBakery", [10, 10, 120, 30], 0.98),
                ("2020-05-01", [10, 40, 100, 60], 0.95),
                ("$12.50", [150, 70, 220, 95], 0.99),
            ]
        ),
        ner_runner=ner_runner or _FakeNERRunner(),
        upload_dir=tmp_path / "uploads",
        settings=Settings(),
    )
    container = AppContainer(
        settings=Settings(),
        rw_engine=engine,
        ro_engine=engine,
        vector_store=store,
        chat_repo=chat_repo,
        doc_repo=doc_repo,
        pipeline=pipeline,
        ingestion_service=ingestion_service,
        owns_engines=True,
    )
    app = create_app(container=container)
    return TestClient(app), container, str(r1.doc_id)


@pytest.mark.unit
def test_health_summary_and_benchmarks_endpoints(tmp_path: Path) -> None:
    client, container, _ = _build_test_app(tmp_path)
    try:
        resp_h = client.get("/health")
        assert resp_h.status_code == 200
        h = resp_h.json()
        assert h["status"] == "ok"
        assert h["postgres_rw"] is True
        assert h["postgres_ro"] is True
        assert h["chroma_available"] is True
        assert h["chroma_chunks"] == 2
        assert "bilstm_crf" in h["available_ner_models"]

        resp_s = client.get("/api/analytics/summary")
        assert resp_s.status_code == 200
        s = resp_s.json()
        assert s["db_summary"]["documents"] == 2
        assert s["currencies"]["USD"] == 1

        resp_b = client.get("/api/benchmarks")
        assert resp_b.status_code == 200
        b = resp_b.json()
        names = {m["model_name"] for m in b["models"]}
        assert {"layoutlmv3", "bigru_crf", "bilstm_crf", "birnn_crf", "hmm"} <= names
        bilstm = next(m for m in b["models"] if m["model_name"] == "bilstm_crf")
        assert bilstm["per_entity"]["TOTAL"]["f1"] > 0.75
    finally:
        container.close()


@pytest.mark.unit
def test_documents_list_detail_image_security_and_review_sync(tmp_path: Path) -> None:
    client, container, seed1_id = _build_test_app(tmp_path)
    try:
        resp_all = client.get("/api/documents")
        assert resp_all.status_code == 200
        assert resp_all.json()["total"] == 2

        resp_filtered = client.get("/api/documents", params={"needs_review": "true", "split": "train"})
        assert resp_filtered.status_code == 200
        assert resp_filtered.json()["total"] == 1
        assert resp_filtered.json()["items"][0]["seller_name"] == "CafeLuna"

        resp_flag = client.get("/api/documents", params={"anomaly_flag": "MATH_MISMATCH"})
        assert resp_flag.status_code == 200
        assert resp_flag.json()["total"] == 1

        resp_detail = client.get(f"/api/documents/{seed1_id}")
        assert resp_detail.status_code == 200
        assert resp_detail.json()["math_reconciled"] is False

        assert client.get("/api/documents/not-a-uuid").status_code == 422
        assert client.get(f"/api/documents/{uuid4()}").status_code == 404

        # Path traversal filename must NEVER resolve outside data/
        walmart_id = next(
            it["doc_id"] for it in resp_all.json()["items"] if it["seller_name"] == "Walmart"
        )
        assert _resolve_safe_image_path("../../etc/passwd") is None
        assert client.get(f"/api/documents/{walmart_id}/image").status_code == 404

        # Review correction recomputes math_reconciled + syncs ChromaDB
        indexed_before = len(container.vector_store.indexed)
        patch_resp = client.patch(
            f"/api/documents/{seed1_id}/review",
            json={
                "total_amount": "11.00",
                "line_items": [{"description": "Espresso", "quantity": "2", "line_total": "10.00"}],
                "verification_status": "VERIFIED",
                "correction_note": "Confirmed total $11.00",
            },
        )
        assert patch_resp.status_code == 200
        updated = patch_resp.json()
        assert updated["total_amount"] == pytest.approx(11.0)
        assert updated["line_items_sum"] == pytest.approx(10.0)
        assert updated["reconciliation_diff"] == pytest.approx(0.0)
        assert updated["math_reconciled"] is True
        assert updated["verification_status"] == "VERIFIED"
        assert updated["needs_review"] is False
        assert updated["status"] == "verified"
        assert "MATH_MISMATCH" not in updated["anomaly_flags"]
        assert len(container.vector_store.indexed) == indexed_before + 1
        reindexed = container.vector_store.indexed[-1]
        assert isinstance(reindexed, NormalizedReceipt)
        assert reindexed.sample_id == "SEED_001"
        assert reindexed.math_reconciled is True
        assert len(reindexed.line_items) == 1
        assert reindexed.line_items[0].description == "Espresso"

        # Deleting a non-upload record must NOT unlink external files
        raw_sentinel = tmp_path / "raw_keep.jpeg"
        raw_sentinel.write_bytes(b"RAWDATA")
        del_seed = client.delete(f"/api/documents/{seed1_id}")
        assert del_seed.status_code == 200
        assert del_seed.json()["deleted"] is True
        assert raw_sentinel.exists()
        assert client.get(f"/api/documents/{seed1_id}").status_code == 404
        assert client.delete(f"/api/documents/{seed1_id}").status_code == 404
        assert client.delete("/api/documents/not-a-uuid").status_code == 422
    finally:
        container.close()


@pytest.mark.unit
def test_upload_digital_pdf_image_ocr_error_and_ingest_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, container, _ = _build_test_app(tmp_path)
    try:
        # 1. Digital PDF ingestion (PyMuPDF words, no OCR needed)
        pdf_resp = client.post(
            "/api/documents/upload",
            files={"file": ("receipt.pdf", _make_pdf_bytes(digital=True), "application/pdf")},
            data={"model_name": "bilstm_crf"},
        )
        assert pdf_resp.status_code == 201
        pdf_doc = pdf_resp.json()["document"]
        assert pdf_doc["seller_name"] == "CoffeeHouse"
        assert pdf_doc["total_amount"] == pytest.approx(12.50)

        # 2. Image upload via injected OCRAdapter
        img_resp = client.post(
            "/api/documents/upload",
            files={"file": ("bakery.png", _make_png_bytes(), "image/png")},
            data={"model_name": "bilstm_crf"},
        )
        assert img_resp.status_code == 201
        img_doc = img_resp.json()["document"]
        assert img_doc["seller_name"] == "MockBakery"
        assert img_doc["total_amount"] == pytest.approx(12.50)

        # 3. Pre-tokenized JSON ingestion
        tok_resp = client.post(
            "/api/documents/ingest-tokens",
            json={
                "tokens": ["TokenMart", "2020-05-01", "$19.99"],
                "bboxes": [[10, 10, 100, 30], [10, 40, 100, 60], [120, 70, 200, 95]],
                "filename": "tok.json",
                "model_name": "bilstm_crf",
            },
        )
        assert tok_resp.status_code == 201
        assert tok_resp.json()["document"]["seller_name"] == "TokenMart"

        # 4. Unsupported extension -> 400
        bad_resp = client.post(
            "/api/documents/upload",
            files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
        )
        assert bad_resp.status_code == 400

        # 5. Corrupted JPEG and corrupted PDF -> 422 (never 500)
        corrupt_jpg = client.post(
            "/api/documents/upload",
            files={"file": ("corrupt.jpeg", b"NOT_A_JPEG_BYTES", "image/jpeg")},
        )
        assert corrupt_jpg.status_code == 422

        corrupt_pdf = client.post(
            "/api/documents/upload",
            files={"file": ("corrupt.pdf", b"%PDF-corrupt", "application/pdf")},
        )
        assert corrupt_pdf.status_code == 422

        # 6. Oversized upload (> 10 MB) -> 413
        oversized = client.post(
            "/api/documents/upload",
            files={"file": ("huge.pdf", b"0" * (10 * 1024 * 1024 + 1), "application/pdf")},
        )
        assert oversized.status_code == 413

        # 7. DELETE removes uploaded file strictly inside data/uploads/ (when under data/uploads) + DB/vector
        del_img = client.delete(f"/api/documents/{img_doc['doc_id']}")
        assert del_img.status_code == 200
        assert del_img.json() == {"deleted": True, "doc_id": img_doc["doc_id"]}
        assert client.get(f"/api/documents/{img_doc['doc_id']}").status_code == 404
        assert client.delete(f"/api/documents/{img_doc['doc_id']}").status_code == 404

        # Verify _unlink_if_uploaded_file deletes strictly under project data/uploads/
        from idp_analytics.config import resolve_path
        from idp_analytics.storage.postgres.document_repository import _unlink_if_uploaded_file

        uploads_dir = resolve_path("data/uploads")
        uploads_dir.mkdir(parents=True, exist_ok=True)
        temp_up = uploads_dir / "_unit_test_delete_guard.png"
        temp_up.write_bytes(b"png")
        _unlink_if_uploaded_file("data/uploads/_unit_test_delete_guard.png")
        assert not temp_up.exists()

        outside_file = tmp_path / "outside_keep.png"
        outside_file.write_bytes(b"keep")
        _unlink_if_uploaded_file(str(outside_file))
        assert outside_file.exists()

        # 8. OCRUnavailableError -> 503
        monkeypatch.setattr(
            container.ingestion_service,
            "ocr_adapter",
            OCRAdapter(custom_runner=lambda _: (_ for _ in ()).throw(OCRUnavailableError("No OCR"))),
        )
        err_resp = client.post(
            "/api/documents/upload",
            files={"file": ("scan.png", _make_png_bytes(), "image/png")},
        )
        assert err_resp.status_code == 503
        assert err_resp.json()["error_type"] == "OCRUnavailableError"
    finally:
        container.close()


@pytest.mark.unit
def test_chat_endpoints_and_missing_key_503(tmp_path: Path) -> None:
    client, container, _ = _build_test_app(tmp_path)
    try:
        ask_resp = client.post("/api/chat", json={"question": "How many docs?"})
        assert ask_resp.status_code == 200
        payload = ask_resp.json()
        sid = payload["session_id"]
        assert payload["sql_rows"] == [{"doc_count": 2}]

        sess_list = client.get("/api/chat/sessions")
        assert sess_list.status_code == 200
        assert any(s["session_id"] == sid for s in sess_list.json())

        sess_detail = client.get(f"/api/chat/sessions/{sid}")
        assert sess_detail.status_code == 200
        assert len(sess_detail.json()["messages"]) == 2

        created = client.post("/api/chat/sessions", json={"title": "Manual thread"})
        assert created.status_code == 201
        created_sid = created.json()["session_id"]

        assert client.delete(f"/api/chat/sessions/{created_sid}").status_code == 200
        assert client.get(f"/api/chat/sessions/{created_sid}").status_code == 404
        assert client.get("/api/chat/sessions/bad-uuid").status_code == 422
    finally:
        container.close()

    # Missing API key maps to 503 cleanly
    client_no_key, container_no_key, _ = _build_test_app(
        tmp_path / "nokey",
        llm_client=_FakeLLM(raise_missing_key=True),
    )
    try:
        resp_503 = client_no_key.post("/api/chat", json={"question": "Hi?"})
        assert resp_503.status_code == 503
        assert resp_503.json()["error_type"] == "MissingAPIKeyError"
    finally:
        container_no_key.close()


@pytest.mark.unit
def test_local_bilstm_crf_checkpoint_cpu_smoke() -> None:
    if "bilstm_crf" not in list_available_models():
        pytest.skip("bilstm_crf checkpoint not present")
    runner = LocalNERRunner(default_model="bilstm_crf", device="cpu")
    tokens = ["WALMART", "DATE", "01/15/2020", "MILK", "$3.50", "TOTAL", "$3.50"]
    tags = runner.predict_tags("bilstm_crf", tokens)
    assert len(tags) == len(tokens)
    assert all(tag == "O" or tag.startswith(("B-", "I-")) for tag in tags)
    assert any(tag.endswith("TOTAL") for tag in tags)
    assert datetime.now(UTC) is not None


class _StaticTagNERRunner:
    def __init__(self, tags: list[str]) -> None:
        self._tags = list(tags)

    def predict_tags(self, model_name: str | None, tokens: list[str], *_: Any, **__: Any) -> list[str]:  # noqa: ARG002
        assert len(tokens) == len(self._tags)
        return list(self._tags)


@pytest.mark.unit
def test_upload_merges_same_line_prod_items_and_bridges_short_o(tmp_path: Path) -> None:
    tokens = ["LEFFE", "BEER", "12.99", "KELLOGGS", "SPECILA", "K", "CHO", "2.99", "TOTAL", "15.98"]
    bboxes = [
        [100, 100, 200, 140],
        [220, 100, 310, 140],
        [700, 100, 820, 140],
        [100, 160, 240, 200],
        [260, 160, 390, 200],
        [410, 160, 440, 200],
        [460, 160, 530, 200],
        [700, 160, 820, 200],
        [100, 240, 220, 280],
        [700, 240, 820, 280],
    ]
    raw_tags = [
        "B-PROD_ITEM",
        "B-PROD_ITEM",
        "B-PROD_PRICE",
        "B-PROD_ITEM",
        "B-PROD_ITEM",
        "O",
        "B-PROD_ITEM",
        "B-PROD_PRICE",
        "O",
        "B-TOTAL",
    ]
    client, container, _ = _build_test_app(tmp_path, ner_runner=_StaticTagNERRunner(raw_tags))
    try:
        detail = container.ingestion_service.ingest_tokens(
            tokens,
            bboxes,
            filename="pionner.jpeg",
            model_name="layoutlmv3",
            source_type="upload",
        )
        assert len(detail.line_items) == 2
        assert detail.line_items[0].description == "LEFFE BEER"
        assert detail.line_items[0].line_total == pytest.approx(12.99)
        assert detail.line_items[1].description == "KELLOGGS SPECILA K CHO"
        assert detail.line_items[1].line_total == pytest.approx(2.99)
        assert "INCOMPLETE_LINE_ITEMS" not in detail.anomaly_flags
        assert detail.math_reconciled is True

        # Non-upload source_type must NOT alter raw BIO tags
        wild_detail = container.ingestion_service.ingest_tokens(
            tokens,
            bboxes,
            filename="wild.jpeg",
            model_name="layoutlmv3",
            source_type="wildreceipt",
        )
        assert len(wild_detail.line_items) == 5
        assert "INCOMPLETE_LINE_ITEMS" in wild_detail.anomaly_flags
    finally:
        client.close()
        container.close()


@pytest.mark.unit
def test_merge_same_line_prod_items_guardrails() -> None:
    from idp_analytics.ingestion.service import _merge_same_line_prod_items

    # 1. Different Y-rows must stay separate
    diff_row = _merge_same_line_prod_items(
        ["MILK", "BREAD"],
        ["B-PROD_ITEM", "B-PROD_ITEM"],
        [[100, 100, 200, 130], [100, 200, 220, 230]],
    )
    assert diff_row == ["B-PROD_ITEM", "B-PROD_ITEM"]

    # 2. Separated by B-PROD_PRICE on the same row must stay separate
    price_sep = _merge_same_line_prod_items(
        ["MILK", "3.50", "BREAD"],
        ["B-PROD_ITEM", "B-PROD_PRICE", "B-PROD_ITEM"],
        [[100, 100, 180, 130], [200, 100, 260, 130], [280, 100, 360, 130]],
    )
    assert price_sep == ["B-PROD_ITEM", "B-PROD_PRICE", "B-PROD_ITEM"]

    # 3. Large horizontal gap (two-column layout) must stay separate
    wide_gap = _merge_same_line_prod_items(
        ["MILK", "BREAD"],
        ["B-PROD_ITEM", "B-PROD_ITEM"],
        [[100, 100, 180, 130], [500, 100, 580, 130]],
    )
    assert wide_gap == ["B-PROD_ITEM", "B-PROD_ITEM"]

    # 4. Intervening numeric/price O token or >2 O tokens must NOT bridge
    numeric_o = _merge_same_line_prod_items(
        ["MILK", "12.99", "BREAD"],
        ["B-PROD_ITEM", "O", "B-PROD_ITEM"],
        [[100, 100, 180, 130], [195, 100, 255, 130], [270, 100, 350, 130]],
    )
    assert numeric_o == ["B-PROD_ITEM", "O", "B-PROD_ITEM"]

    summary_o = _merge_same_line_prod_items(
        ["MILK", "TOTAL", "BREAD"],
        ["B-PROD_ITEM", "O", "B-PROD_ITEM"],
        [[100, 100, 180, 130], [195, 100, 255, 130], [270, 100, 350, 130]],
    )
    assert summary_o == ["B-PROD_ITEM", "O", "B-PROD_ITEM"]

    too_many_o = _merge_same_line_prod_items(
        ["A", "B", "C", "D", "E"],
        ["B-PROD_ITEM", "O", "O", "O", "B-PROD_ITEM"],
        [
            [100, 100, 120, 130],
            [130, 100, 150, 130],
            [160, 100, 180, 130],
            [190, 100, 210, 130],
            [220, 100, 240, 130],
        ],
    )
    assert too_many_o == ["B-PROD_ITEM", "O", "O", "O", "B-PROD_ITEM"]


@pytest.mark.unit
def test_documents_upload_split_and_source_filtering(tmp_path: Path) -> None:
    client, container, _ = _build_test_app(tmp_path)
    try:
        r_pdf = client.post(
            "/api/documents/upload",
            files={"file": ("u1.pdf", _make_pdf_bytes(digital=True), "application/pdf")},
            data={"model_name": "bilstm_crf"},
        )
        assert r_pdf.status_code == 201
        r_img = client.post(
            "/api/documents/upload",
            files={"file": ("u2.png", _make_png_bytes(), "image/png")},
            data={"model_name": "bilstm_crf"},
        )
        assert r_img.status_code == 201

        assert client.get("/api/documents").json()["total"] == 4

        up_split = client.get("/api/documents", params={"split": "upload", "limit": 1, "offset": 0})
        assert up_split.status_code == 200
        assert up_split.json()["total"] == 2
        assert len(up_split.json()["items"]) == 1
        assert up_split.json()["items"][0]["source"] == "upload"

        up_page2 = client.get("/api/documents", params={"split": "upload", "limit": 1, "offset": 1})
        assert up_page2.status_code == 200
        assert up_page2.json()["total"] == 2
        assert len(up_page2.json()["items"]) == 1

        up_src = client.get("/api/documents", params={"source": "upload"})
        assert up_src.status_code == 200
        assert up_src.json()["total"] == 2
        assert all(it["source"] == "upload" for it in up_src.json()["items"])
    finally:
        client.close()
        container.close()
