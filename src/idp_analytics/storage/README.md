# Receipt normalization

Call `normalize_receipt(sample_id, tokens, bio_tags, bboxes, confidences, image_path=...)`
for one receipt. Boxes and scores are optional. Use ordered words, WildReceipt BIO strings,
and word-aligned XYXY boxes on the 0-1000 scale. Pass a stable, globally unique sample ID.
Both stores must reuse `receipt.doc_id` from `receipt_id(sample_id)`. Do not regenerate it.

The return type extends ExtractedInvoice. The database status uses the existing
processed/needs_review vocabulary. The separate verification_status is VERIFIED or
UNVERIFIED. Keep original_spans, candidates, corrections and anomaly_flags in the
audit record. These extra fields are not columns of the current invoices table.
Use `to_chroma_document(receipt)` and `to_chroma_metadata(receipt)` for indexing.
Metadata omits absent fields and estimates. Keep Decimal values for SQL calculations.

- A single price is the line total. Two prices are unit price then line total.
  Without boxes, descriptions start rows and quantities may precede them.
- reconciliation_diff is total minus (subtotal or complete item sum) minus known
  tax and tip. Missing amounts remain null. A missing comparison yields null.
  A difference above 0.01 triggers a second read if the original image is available.
- Supply a local image and install PaddleOCR 3.x and PaddlePaddle (CPU) via the OCR extra,
  or inject an ocr_reader(path) returning labeled Candidate objects. The adapter
  uses local PP-OCRv5_mobile_det and en_PP-OCRv5_mobile_rec inference directories
  under ~/.paddlex/official_models. Override the paths with RECEIPT_DET_MODEL_DIR
  and RECEIPT_REC_MODEL_DIR. Missing weights yield OCR_UNAVAILABLE without
  downloading models or falling back to EasyOCR. Low confidence (default below 0.80), unavailable OCR,
  unresolved discrepancies and missing required fields prompt review.
- Numeric slash dates try month first. A bare dollar symbol maps to USD.
  Confirm these defaults before importing other locales.

## Batch ingestion

Provision receipt_ingestion_log using the DDL in scripts/init_postgres.sql.
Existing databases need the new table and index applied separately.
Call `postgres.ingestion_log.normalize_for_batch(connection, batch_id, sample_id,
tokens, bio_tags, bboxes=..., image_path=...)` with a dedicated psycopg
autocommit connection. Use a new batch ID per run. Skip None results and let
RecurringAlignmentError stop the batch. Do not index skipped receipts.

The tagging or manual review step supplies CorrectionEvidence with a job or
review reference and token_digest(tokens) captured on that step's input.
The importer must verify the reference belongs to a fresh job or documented
review. The helper checks the digest and alignment but cannot authenticate an
external job. Retagging requires the original tokens. Manual corrections can
replace them. The log commits failures independently of receipt storage.

## ChromaDB & RAG retrieval

Use `chroma.ChromaVectorStore.from_settings()` for persistent local storage
(`CHROMA_PERSIST_DIR`, default `./chroma_data`) or `mode="http"` for the Docker
ChromaDB service (`CHROMA_HOST`, `CHROMA_PORT`). Embeddings are generated
explicitly by `chroma.OnnxMiniLMEmbedder` (Chroma's local `all-MiniLM-L6-v2`
ONNX model on CPU). Set `CHROMA_ONNX_MODEL_DIR` to point at a pre-downloaded
model directory when running offline.

- Single-page receipts and invoices are stored as one full-document chunk with
  deterministic chunk ID `<doc_id>:0` and `metadata["doc_id"] == receipt.doc_id`
  matching PostgreSQL. Reports are split into overlapping word windows.
- `index_document()` / `index_documents()` upsert idempotently and prune stale
  chunks if a re-indexed document shrinks.
- `idp_analytics.analytics.RAGRetriever(store)` retrieves chunks (optionally
  scoped by SQL-filtered `doc_ids` and Chroma metadata `where` filters), builds
  cited context, and accepts an optional `generator(query, context)` callable
  for LLM answer synthesis.
