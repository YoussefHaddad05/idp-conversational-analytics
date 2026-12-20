# DocuMind AI — Intelligent Document Processing & Conversational Analytics

An end-to-end Intelligent Document Processing (IDP) and Conversational Analytics platform that transforms unstructured invoices, receipts, and financial PDFs into normalized PostgreSQL records and searchable ChromaDB vector embeddings, benchmarks five NLP sequence-labeling architectures, and answers analytical and semantic questions via a hybrid Text-to-SQL + RAG engine.

## Architecture Highlights
- **Hybrid Ingestion & OCR:** Digital PDF layer extraction (`PyMuPDF` / `pdfplumber`) + OpenCV preprocessing & `PaddleOCR` / `EasyOCR` fallback, normalized through a deterministic reading-order sorter into [`DocumentTokens`](src/idp_analytics/schemas.py).
- **5-Architecture NLP Benchmark:** Controlled `seqeval` entity-level evaluation across **HMM**, **BiRNN**, **BiLSTM-CRF**, **BiGRU-CRF**, and **Transformers** (`bert-base-uncased` & `microsoft/layoutlmv3-base`) on `mathieu1256/FATURA2-invoices`.
- **Dual Storage:** Normalized relational tables in **PostgreSQL** (`documents`, `invoices`, `line_items`, `chat_*`) + metadata-synchronized document chunks in **ChromaDB**.
- **Conversational Analytics:** 3-way router (`analytical` -> guarded read-only Text-to-SQL, `semantic` -> ChromaDB RAG, `hybrid` -> SQL-to-filtered-RAG) with validated [`ChartSpec`](src/idp_analytics/schemas.py) JSON visualizations and document summarization.

## Quickstart (Onboarding)

1. **Create and activate a Python 3.11+ virtual environment, then install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # Linux/macOS: source .venv/bin/activate
   pip install -e ".[dev,ml]"
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```

3. **Start PostgreSQL & ChromaDB via Docker:**
   ```bash
   docker compose up -d
   ```

4. **Prepare the FATURA2 dataset, frozen BIO labels, and canonical splits:**
   ```bash
   python scripts/prepare_data.py
   ```

5. **Verify unit tests and lint:**
   ```bash
   python -m pytest
   python -m ruff check .
   ```

## Master Plan & Roadmap
See [plan.md](plan.md) for the complete architectural specification, data hygiene rules, guardrails, and phased implementation checklist.
