# DocuMind AI — Intelligent Document Processing & Conversational Analytics

An end-to-end Intelligent Document Processing (IDP) and Conversational Analytics platform that transforms unstructured receipts, invoices, and financial PDFs into normalized PostgreSQL records and searchable ChromaDB vector embeddings, benchmarks **6 NLP sequence-labeling models**, and answers analytical and semantic questions via a hybrid Text-to-SQL + RAG engine.

## Architecture Highlights
- **WildReceipt Benchmark Contract (`25` Values-Only IOB2 Labels):** Built on the official OpenMMLab **WildReceipt** dataset (`1,739` real receipt photos: `1,014` train / `253` val / `472` official test across `split_mode="official"`), with 12 active entities (`STORE_NAME`, `STORE_ADDR`, `TEL`, `DATE`, `TIME`, `PROD_ITEM`, `PROD_QUANTITY`, `PROD_PRICE`, `SUBTOTAL`, `TAX`, `TIPS`, `TOTAL`) and keys/background mapped to `O`.
  *(Prior prototyping on synthetic `mathieu1256/FATURA2-invoices` is archived permanently at Git tag `archive/fatura2-v1`.)*
- **Hybrid Ingestion & OCR:** Digital PDF layer extraction (`PyMuPDF` / `pdfplumber`) + OpenCV preprocessing & `PaddleOCR` / `EasyOCR` fallback, normalized through a deterministic reading-order sorter into [`DocumentTokens`](src/idp_analytics/schemas.py).
- **6-Model NLP Benchmark (5 of 6 Locked on `main`):** Controlled `seqeval` strict (`IOB2`) entity-level evaluation on `official/test` (`472` docs) across **HMM** (`0.8154` Micro / `0.7452` Macro), **BiRNN-CRF** (`0.9067` / `0.8694`), **BiLSTM-CRF** (`0.9168` / `0.8802`), **BiGRU-CRF** (`0.9176` / `0.8810`), and **LayoutLMv3** (`0.9484` / `0.9118`, `482.8 MB` weights stored externally), plus upcoming **BERT** (`bert`).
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

4. **Prepare the WildReceipt dataset, frozen 25-tag BIO schema, and canonical splits:**
   ```bash
   python scripts/prepare_data.py
   ```

5. **Verify unit tests and lint:**
   ```bash
   python -m pytest -v
   python -m ruff check .
   ```

## Master Plan & Teammate Playbook
See [plan.md](plan.md) for the complete WildReceipt data contract, teammate quick-start workflow, 6-model benchmark guide, Phase 4–6 database/analytics architecture, and repository guardrails.
