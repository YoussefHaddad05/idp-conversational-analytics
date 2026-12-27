# DocuMind AI — Intelligent Document Processing & Conversational Analytics

An end-to-end **Intelligent Document Processing (IDP)** and **Conversational Analytics** platform for real-world financial receipts. DocuMind AI ingests scanned receipts and digital PDFs, benchmarks **5 sequence-labeling NER architectures** on the OpenMMLab **WildReceipt** corpus (`1,739` receipts, `8,512` line items, `25` values-only IOB2 labels), enforces deterministic financial reconciliation & anomaly auditing into **PostgreSQL** and **ChromaDB**, supports split-pane Human-in-the-Loop (HITL) review, and powers hybrid Text-to-SQL + Vector RAG conversational analytics in a **Next.js 15** web interface.

---

## System Architecture

```text
+-------------------------------------------------------------------+
| Next.js 15 App Router UI (frontend/, TypeScript, Tailwind,        |
| Recharts) — /, /upload, /documents, /documents/[docId],           |
|             /chat, /benchmarks                                    |
+---------------------------------+---------------------------------+
                                  | Same-origin /backend/* proxy
                                  v (next.config.ts -> BACKEND_URL)
+-------------------------------------------------------------------+
| FastAPI Backend (15 endpoints across 5 routers, port 8000)        |
|  health | analytics | documents | chat | benchmarks               |
+---+-----------------------------+-----------------------------+---+
    |                             |                             |
    v                             v                             v
+-----------------------+ +-------------------+ +-------------------+
| Live Ingestion & NER  | | Dual Storage      | | Hybrid Analytics  |
| - PyMuPDF / pdfplumber| | - PostgreSQL 16   | | - 3-Way Router:   |
| - PaddleOCR (CPU)     | |   documents       | |   analytical      |
| - 5 Local NER Models  | |   invoices        | |   semantic        |
| - Upload same-row     | |   line_items      | |   hybrid          |
|   PROD_ITEM merger    | |   chat_sessions   | | - Guarded RO SQL  |
| - Math & anomaly      | |   chat_messages   | | - SQL -> $in RAG  |
|   normalizer          | | - ChromaDB (1,739)| | - 7-type ChartSpec|
+-----------------------+ +-------------------+ +-------------------+
```

---

## Key Features

- **Overview Dashboard ([`/`](frontend/src/app/page.tsx)):** Live `/health` connectivity panel (PostgreSQL RW/RO, ChromaDB chunk count, PaddleOCR, loaded NER checkpoints), corpus KPI cards (`1,739` receipts, `8,512` line items, reconciliation rate), and interactive store, currency, and clickable anomaly charts.
- **Live Upload & Extraction ([`/upload`](frontend/src/app/upload/page.tsx)):** Drag-and-drop receipt images (`PNG`, `JPG`, `JPEG`, `WEBP`, `BMP`, `TIFF`) or `PDF` files (`<= 10 MB`), selectable local NER model (`bilstm_crf`, `layoutlmv3`, `bigru_crf`, `birnn_crf`, `hmm`), PaddleOCR / PyMuPDF extraction, upload-only same-row `PROD_ITEM` phrase merging, and immediate PostgreSQL + ChromaDB indexing.
- **Receipts Explorer & Split-Pane HITL Review ([`/documents`](frontend/src/app/documents/page.tsx), [`/documents/[docId]`](frontend/src/app/documents/%5BdocId%5D/page.tsx)):** Filterable review queue (`needs_review`, `split`, `seller_name`, `anomaly_flag`, `currency`, `verification_status`, `search`), zoomable receipt image viewer, inline invoice & line-item editor, deterministic math reconciliation (`subtotal + tax + tip == total`), and atomic PostgreSQL + ChromaDB resynchronization on **Save & Verify**.
- **Conversational Analytics ([`/chat`](frontend/src/app/chat/page.tsx)):** Persistent PostgreSQL multi-turn chat sessions (`chat_sessions`, `chat_messages`), 3-way intent routing (`analytical`, `semantic`, `hybrid`), interactive Recharts visualization across all **7 `ChartSpec` types** (`bar`, `line`, `area`, `pie`, `scatter`, `kpi`, `table`), collapsible generated SQL & result tables, and clickable `[Source N]` receipt citations.
- **NLP Benchmark Lab ([`/benchmarks`](frontend/src/app/benchmarks/page.tsx)):** Sortable comparison of all **5 evaluated models** across Micro-F1, Macro-F1 / SF-Macro-F1, Exact Document Accuracy, CPU inference latency (`ms/doc`), parameter count, checkpoint size, and `12`-entity per-class F1 breakdown.

---

## Platform Screenshots

### Overview Dashboard (`/`)
![Overview Dashboard](docs/screenshots/01-overview-dashboard.jpeg)
*Live KPI summary (`1,739` receipts, `8,512` line items), PostgreSQL/ChromaDB/PaddleOCR/NER health panel, and store & currency charts.*

### Live Upload & Extraction (`/upload`)
![Live Upload & Extraction](docs/screenshots/02-upload-extraction.jpeg)
*Receipt upload processed with `layoutlmv3` (`Subtotal 15.98`, `Tax 1.15`, `Total 17.13`, `Reconciled`) showing merged multi-word line items (`LEFFE BEER`, `KELLOGGS SPECILA K CHO`).*

### Receipts Explorer & Review Queue (`/documents`)
![Receipts Explorer & Review Queue](docs/screenshots/03-documents-queue.jpeg)
*Searchable and filterable review queue displaying reconciliation badges, anomaly flags (`INCOMPLETE_LINE_ITEMS`, `MATH_MISMATCH`, `DUPLICATE_TOTAL_SPAN`), and HITL review triggers.*

### Conversational Analytics (`/chat`)
![Conversational Analytics](docs/screenshots/04-conversational-analytics.jpeg)
*Persistent chat sessions alongside an `ANALYTICAL` Text-to-SQL response (`What are the top 5 stores by total spend?`) and Recharts bar visualization.*

### NLP Model Benchmark Lab (`/benchmarks`)
![NLP Model Benchmark Lab](docs/screenshots/05-benchmark-lab.jpeg)
*Interactive Micro-F1 vs. SF-Macro-F1 comparison, CPU latency vs. accuracy scatter plot, and sortable leaderboard.*

### Infrastructure & Database
![Docker PostgreSQL Container Image](docs/screenshots/06-docker-postgres.png)
*Docker Desktop running the local `postgres:16-alpine` (`PG_VERSION=16.16`) database image (`IN USE`).*

![DBeaver PostgreSQL Tables & Query](docs/screenshots/07-dbeaver-database.png)
*DBeaver connected to local PostgreSQL (`localhost:5432`) inspecting `documents`, `line_items`, `chat_messages`, and a joined SQL query for `train_1131`.*

---

## Official 5-Model WildReceipt Benchmark

All models are evaluated under identical conditions on the official OpenMMLab **WildReceipt** `test` split (`472` receipts, `split_mode="official"`, strict `seqeval` IOB2 entity matching across all `12` active value entities; `0` zero-support entities so `macro_f1 == support_filtered_macro_f1`). Metrics are sourced directly from [`reports/benchmark_summary.csv`](reports/benchmark_summary.csv) and `reports/metrics/*_official.json`.

| Model | Micro-F1 | Macro-F1 (SF-Macro-F1) | Exact Doc Acc | Avg Latency (`p95`) | Parameters | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| **`layoutlmv3`** | **0.9484** | **0.9118** | **26.27%** | `99.41 ms` (`144.69 ms`) | `126,544,311` | `482.75 MB` |
| **`bigru_crf`** | `0.9176` | `0.8810` | `14.83%` | `14.16 ms` (`22.65 ms`) | `1,273,820` | `4.96 MB` |
| **`bilstm_crf`** | `0.9168` | `0.8802` | `15.25%` | `13.88 ms` (`23.16 ms`) | `2,385,884` | `9.20 MB` |
| **`birnn_crf`** | `0.9067` | `0.8694` | `12.50%` | `14.62 ms` (`23.19 ms`) | `1,017,308` | `3.98 MB` |
| **`hmm`** | `0.8154` | `0.7452` | `4.03%` | **`1.29 ms`** (`2.93 ms`) | `48,764` | **`0.19 MB`** |

---

## Quickstart (Local Setup & Run)

### 1. Prerequisites
- **Python 3.11+** (`requires-python >= 3.11`)
- **Node.js 20+** and `npm`
- **Docker Desktop** (for PostgreSQL 16)
- **LLM API Key** (e.g., Gemini `LLM_API_KEY` for Conversational Analytics `/chat`)

### 2. Install Dependencies & Configure Environment
```bash
# 1. Create and activate a Python virtual environment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

# 2. Install backend, ML, OCR, API, and dev dependencies
pip install -e ".[dev,ml,ocr,api]"

# 3. Configure root and frontend environment files
cp .env.example .env
# Edit .env and set LLM_API_KEY (keep .env untracked)
cp frontend/.env.example frontend/.env.local
```

### 3. Start PostgreSQL & Seed WildReceipt (`1,739` Receipts)
```bash
# Start PostgreSQL 16 (binds 127.0.0.1:5432 by default)
docker compose up -d postgres

# If starting from raw WildReceipt data, generate processed parquets & splits
python scripts/prepare_data.py

# Seed PostgreSQL (documents, invoices, line_items) and persistent ChromaDB (./chroma_data)
python scripts/seed_local_db.py --splits train val test --source ground_truth
python scripts/seed_chroma.py --splits train val test --mode persistent --verify-postgres
```

### 4. Run Backend & Frontend Servers
```bash
# Terminal 1 — FastAPI backend (port 8000)
python -m uvicorn idp_analytics.api.app:app --reload --host 127.0.0.1 --port 8000

# Terminal 2 — Next.js frontend (port 3000)
cd frontend
npm install
npm run dev
```

### 5. Access URLs & Proxy Note
- **Web App (Next.js UI):** `http://localhost:3000`
- **Interactive API Docs (Swagger UI):** `http://127.0.0.1:8000/docs`
- **Zero-CORS Proxy Architecture:** `frontend/src/lib/api.ts` sends requests to same-origin `/backend/*`, which `frontend/next.config.ts` (`rewrites`, `proxyTimeout: 120_000`, `middlewareClientMaxBodySize: "25mb"`) forwards server-side to `BACKEND_URL` (`http://127.0.0.1:8000`). This allows LAN (`http://<host-ip>:3000`) and tunnel demos without CORS failures while preserving FastAPI's `10 MB` upload guard (`HTTP 413`).

---

## API Endpoints Reference (15 Endpoints)

| Method | Path | Router | Description |
|---|---|---|---|
| `GET` | `/health` | `health` | PostgreSQL RW/RO, ChromaDB count, OCR status, and loaded NER checkpoints |
| `GET` | `/api/analytics/summary` | `analytics` | Corpus totals, reconciliation stats, top stores, anomalies, and currencies |
| `GET` | `/api/benchmarks` | `benchmarks` | Official WildReceipt 5-model leaderboard and per-entity F1 breakdown |
| `GET` | `/api/documents` | `documents` | Filterable receipt list (`needs_review`, `split`, `seller_name`, `anomaly_flag`, `currency`, `verification_status`, `search`, `limit`, `offset`) |
| `GET` | `/api/documents/{doc_id}` | `documents` | Full normalized invoice, line items, candidates, and anomaly audit trail |
| `GET` | `/api/documents/{doc_id}/image` | `documents` | Serves local receipt image safely after path-traversal validation |
| `PATCH` | `/api/documents/{doc_id}/review` | `documents` | Persists HITL edits, recomputes reconciliation math, and syncs ChromaDB |
| `DELETE` | `/api/documents/{doc_id}` | `documents` | Removes document from PostgreSQL, ChromaDB, and `data/uploads/` (for uploads) |
| `POST` | `/api/documents/upload` | `documents` | Uploads receipt image or PDF (`<= 10 MB`), runs OCR/PDF + NER + normalizer, indexes both stores |
| `POST` | `/api/documents/ingest-tokens` | `documents` | Runs NER, normalization, and indexing on pre-tokenized words & bounding boxes |
| `POST` | `/api/chat` | `chat` | 3-way conversational analytics (`analytical` / `semantic` / `hybrid`) + `ChartSpec` |
| `GET` | `/api/chat/sessions` | `chat` | Lists persistent conversational analytics sessions |
| `POST` | `/api/chat/sessions` | `chat` | Creates or retrieves a chat session |
| `GET` | `/api/chat/sessions/{session_id}` | `chat` | Fetches session metadata and full message history |
| `DELETE` | `/api/chat/sessions/{session_id}` | `chat` | Deletes a persisted chat session and its messages |

---

## Repository Structure

```text
├── configs/                 # Dataset, labels (25 IOB2 tags), and per-model YAML configs
├── docker-compose.yml       # PostgreSQL 16 (+ optional ChromaDB HTTP container)
├── frontend/                # Next.js 15 App Router UI (TypeScript, Tailwind CSS, Recharts)
│   └── src/
│       ├── app/             # /, /upload, /documents, /documents/[docId], /chat, /benchmarks
│       ├── components/      # AppShell, ChartRenderer, AnomalyBadge, StatusBadge
│       └── lib/             # Typed API client (/backend proxy) & shared TS contracts
├── reports/
│   ├── benchmark_summary.csv
│   └── metrics/             # Official test JSONs (*_official.json) for all 5 models
├── scripts/                 # prepare_data.py, train.py, seed_local_db.py, seed_chroma.py, CLIs
├── src/idp_analytics/
│   ├── analytics/           # llm_client, router, text_to_sql, rag, summarizer, pipeline, charts
│   ├── api/                 # FastAPI app, DI container, exception handlers, 5 routers
│   ├── data/                # WildReceipt downloader, BIO converter, reading order, PyTorch dataset
│   ├── ingestion/           # ocr_adapter, pdf_extractor, ner_runner, ingestion service
│   ├── models/              # hmm, neural (birnn_crf, bilstm_crf, bigru_crf), transformers (layoutlmv3)
│   └── storage/             # normalizer, receipt_spans, postgres/*, chroma/*
└── tests/unit/              # 198 isolated offline unit tests
```

---

## Verification & Quality Commands

```bash
# Backend offline unit tests (198 tests, runs without live API key) and linter
python -m pytest -q
python -m ruff check .

# Frontend TypeScript, ESLint, and production build checks
cd frontend
npx tsc --noEmit
npm run lint
npm run build
```

---

## Dataset & Acknowledgments

- **WildReceipt:** Built on the official OpenMMLab **WildReceipt** receipt information extraction dataset (`1,014` train / `253` validation / `472` official test receipts across `12` active value entities and `25` IOB2 tags).
- **Historical Benchmark Note:** Initial synthetic prototyping on `mathieu1256/FATURA2-invoices` (before migrating cleanly to real-world WildReceipt receipts) is archived permanently at Git tag `archive/fatura2-v1`.
