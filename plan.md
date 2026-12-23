# Project Master Plan: DocuMind AI — Intelligent Document Processing & Conversational Analytics

You are acting as a Principal ML/NLP Engineer and Full-Stack Data Architect helping build a production-grade, academically rigorous repository from scratch. Follow every architectural requirement, data contract, benchmark guardrail, and repository layout rule defined below.

---

## 1. Project Overview & Core Objective

**Project Title:** Intelligent Document Processing (IDP) and Conversational Analytics Platform  
**Repository Name:** `idp-conversational-analytics`

Build an end-to-end system that converts unstructured documents (scanned invoices, receipts, digital PDFs, and financial/business reports) into structured relational records and searchable semantic embeddings, benchmarks five NLP sequence-labeling architectures on automated information extraction, and provides an interactive conversational analytics assistant powered by **Hybrid Routing (Text-to-SQL + RAG)**, **automated interactive visualizations**, and **document summarization**.

### Core Deliverables
1. **Hybrid Document Ingestion & OCR Pipeline:** Direct dataset ingestion for model training/benchmarking, plus live digital PDF parsing and OCR extraction for user-uploaded scans/photos.
2. **5-Architecture NLP Information Extraction Benchmark:** Controlled, apples-to-apples training and evaluation of **HMM, RNN, LSTM, GRU, and Transformers** (text-only BERT/DistilBERT + layout-aware LayoutLMv3) on the exact same splits and entity-level metrics.
3. **Deterministic Normalization & Dual Storage Layer:**
   - **PostgreSQL** for normalized, queryable structured invoice/document fields.
   - **ChromaDB** for chunked document embeddings with synchronized metadata.
4. **Conversational Analytics Engine:** A 3-way intent router (**Analytical** -> Text-to-SQL, **Semantic** -> RAG, **Hybrid** -> SQL-to-filtered-RAG) with SQL guardrails, self-correction loops, and cited answers.
5. **Interactive Visualization & Summarization Layer:** Structured JSON chart specs rendered interactively on the frontend, plus concise document and batch summaries.
6. **Full-Stack Web Application:** Upload documents, inspect/correct extracted fields (human-in-the-loop review), compare model benchmark results, and chat with documents.

---

## 2. Primary Dataset & Data Hygiene Contract

**Primary Training/Benchmark Dataset:** Hugging Face `mathieu1256/FATURA2-invoices` (10,000 multi-layout invoices, 50 templates, 24 classes; HF splits: `train` = 8,600, `test` = 1,400; columns: `image`, `tokens`, `bboxes`, `ner_tags`, `id`; derived from Zenodo `8261508`, CC BY 4.0).

### Mandatory Preprocessing Rules (Enforce Before Any Training)
1. **Canonical Splits (`data/splits/`):**
   - Carve a deterministic validation set out of HF `train` (e.g., 7,200 train / 1,400 val / 1,400 test) and save exact `id` lists to JSON. Every model MUST load splits exclusively from these files.
   - Support two evaluation protocols in the split builder:
     - **Standard / Intra-template split (`splits_intra.json`):** Stratified split matching HF train/test.
     - **Inter-template / unseen-layout split (`splits_inter.json`):** Group by underlying invoice template so test layouts are never seen during training (prevents HMM/RNN layout memorization).
2. **Label Mapping & BIO Conversion:**
   - Inspect integer `ner_tags` and map them to explicit human-readable entity names.
   - Filter or explicitly handle structural non-text placeholder tokens (e.g., `"table"`, `"logo"`).
   - Convert contiguous entity spans into strict **BIO format** (`B-<ENTITY>`, `I-<ENTITY>`, `O`) and save the frozen label vocabulary to `configs/labels.json`.
3. **Spatial Reading-Order Normalization:**
   - Verify whether `tokens` follow true reading order. Implement a deterministic geometric sorter (cluster tokens into lines using Y-center tolerance, then sort left-to-right by X-min) and apply it identically to `(tokens, bboxes, ner_tags)` during data prep and live OCR output.
4. **Bounding-Box Normalization:**
   - Normalize all bounding boxes to the standard `[0, 1000]` integer coordinate space (`[x0, y0, x1, y1]`) required by LayoutLMv3.

---

## 3. System Architecture (4 Stages)

### Stage 1: Hybrid Ingestion & OCR (`src/idp_analytics/ingestion/`)
- **Training Mode:** Reads pre-aligned `(image, tokens, bboxes, ner_tags)` directly from `FATURA2-invoices` (no OCR required during model training).
- **Live Upload Mode (PDFs, PNG, JPG):**
  1. Detect whether a PDF contains an embedded selectable text layer (`PyMuPDF` / `pdfplumber`).
  2. **Digital PDF:** Extract word-level text and bounding boxes directly (zero OCR noise).
  3. **Scanned PDF / Image:** Apply OpenCV preprocessing (300 DPI rasterization, deskewing, adaptive contrast/denoising) -> run **PaddleOCR** (primary) or **EasyOCR** (configurable fallback) -> extract `(tokens, bboxes, ocr_confidences)`.
  4. Pass all outputs through the shared **Reading-Order Sorter** and normalize to a single `DocumentTokens` Pydantic contract.
- **OCR Impact Evaluation Mode:** Run the best trained NER model on the `test` split twice—(a) on ground-truth FATURA2 `tokens` (oracle upper bound) and (b) on live OCR output from the `image` column—to quantify real-world OCR F1 degradation.

### Stage 2: NLP Information Extraction & 5-Model Benchmark (`src/idp_analytics/models/`, `src/idp_analytics/evaluation/`)
All five architectures MUST implement the shared `BaseSequenceTagger` interface (`fit`, `predict`, `save`, `load` in `src/idp_analytics/models/base.py`) using canonical `model_name` identifiers (`hmm`, `birnn` [or `birnn_crf`], `bilstm_crf`, `bigru_crf`, `bert`, `layoutlmv3`) and output word-level BIO tag sequences so evaluation is 100% apples-to-apples.

1. **HMM (`src/idp_analytics/models/hmm/`) — *Pending*:**
   - First-order supervised Hidden Markov Model with Viterbi decoding.
   - **Mandatory OOV Handling:** Map rare/unseen tokens into lexical shape buckets (`[NUM]`, `[CURRENCY]`, `[DATE]`, `[EMAIL]`, `[PHONE]`, `[ALL_CAPS]`, `[INIT_CAP]`, `[MIXED_ALNUM]`) + Lidstone/Laplace smoothing so unseen invoice numbers/dates/vendors do not cause OOV collapse.
2. **BiRNN-CRF (`src/idp_analytics/models/neural/rnn.py`) — *Pending*:**
   - Bidirectional Vanilla RNN in PyTorch using the **same shared `LinearChainCRF` with strict IOB2 transition constraints** and the shared neural embedding/training stack (`WordCharEmbedding`, `SpanShuffleDataset`, `NeuralSequenceTrainer`) as BiLSTM-CRF and BiGRU-CRF, isolating the recurrent cell cleanly without CRF being a confounding factor.
   - An optional no-CRF BiRNN run (`use_crf: false`) may also be logged as a secondary ablation for the final report.
3. **BiLSTM-CRF (`src/idp_analytics/models/neural/bilstm_crf.py`) — *Completed*:**
   - Built on the finalized shared neural stack in `src/idp_analytics/models/neural/`:
     - `WordCharEmbedding` (`embeddings.py`): learned word embeddings + multi-kernel Char-CNN (`[2, 3, 4, 5]`) + 16 text-only lexical/orthographic & 1D relative-position features (`extract_lexical_features`), training-only `word_dropout`, `LayerNorm`, and `LockedDropout`.
     - `LinearChainCRF` (`crf.py`): pure-PyTorch CRF with strict IOB2 transition masking (`build_iob2_constraint_masks`) and `float32` AMP safety.
     - `SpanShuffleDataset` (`augmentation.py`): train-only span-preserving chunk permutation (`permute_bio_chunks`), paired with `NeuralSequenceTrainer` (`trainer.py`) supporting joint CRF + auxiliary class-balanced CE (`aux_ce_weight`, `aux_ce_label_smoothing`), rare-entity `WeightedRandomSampler` (`build_rare_entity_sample_weights`), inverse-sqrt `compute_balanced_class_weights`, separate `crf_weight_decay`, warmup + cosine annealing LR, and `ModelEMA`.
   - **Verified `inter/test` Result (`reports/metrics/bilstm_crf_inter.json`):** `Micro-F1: 0.9834`, `Support-Filtered Macro-F1: 0.9852`, `Exact-Match Doc Accuracy: 90.50%`, `4,538,520` params, `17.57 MB` checkpoint (`artifacts/checkpoints/bilstm_crf_best_model.pt`), `25.88 ms/doc` avg latency (8/9 active entities at `1.0000`, `SELLER_NAME` at `0.8670`, `SELLER_SITE` zero-support in `inter/test`; error-driven progression `0.8427 -> 0.9518 -> 0.9834`).
4. **BiGRU-CRF (`src/idp_analytics/models/neural/bigru_crf.py`) — *Pending*:**
   - Same shared embedding + `LinearChainCRF` + `NeuralSequenceTrainer` stack as BiLSTM-CRF and BiRNN-CRF, replacing LSTM with GRU for a controlled parameter-count, training-speed, and F1 comparison.
5. **Transformers (`src/idp_analytics/models/transformers/`) — *Pending*:**
   - **5A — Text-Only Transformer (`bert-base-uncased` / `distilbert-base-uncased`, `model_name: bert`):** Pure text comparison against HMM/RNN/LSTM/GRU. Use first-subword BIO label alignment (`-100` loss masking on continuation subwords) and sliding-window chunking (max 512 tokens, 64-token stride) for long documents.
   - **5B — Layout-Aware Transformer (`microsoft/layoutlmv3-base`, `model_name: layoutlmv3`):** Multimodal `(tokens + normalized bboxes + image)` model serving as the production extractor demonstrating the F1 jump from 2D layout awareness.

#### Unified Evaluation Metrics (`src/idp_analytics/evaluation/`) — *Completed (`metrics.py` & `base.py`)*
- **Primary:** Strict entity-level **Precision, Recall, Micro-F1, Macro-F1, and support-filtered Macro-F1** (computed strictly over entity classes with test support > 0) via `seqeval` (`mode="strict"`, `scheme=IOB2`) — never rely on raw token accuracy (which `O` and `BUYER` inflate).
- **Per-Entity Breakdown:** F1 table across all active entity types (`TOTAL`, `INVOICE_DATE`, `DUE_DATE`, `INVOICE_NUMBER`, `SELLER_NAME`, `SELLER_SITE`, `BUYER`, `BILL_TO`, `SHIP_TO`, `TOTAL_WORDS`), explicitly flagging zero-support test classes (e.g., `SELLER_SITE` in `splits_inter` test).
- **Class Imbalance Mitigation:** Supported via inverse-sqrt `compute_balanced_class_weights`, `build_rare_entity_sample_weights` + `WeightedRandomSampler`, and auxiliary calibrated CE (`aux_ce_weight`, `aux_ce_label_smoothing`) in neural models (and optional class-weighted loss in Transformer configs) to protect minority entities (`SELLER_SITE`, `DUE_DATE`, `SELLER_NAME`, `BILL_TO`).
- **Operational Metrics:** Exact-match document accuracy, single-document inference latency (`avg_latency_ms`, `p95_latency_ms`), parameter count, and checkpoint size.
- **Artifact & Checkpoint Output:** `save_metrics_report` writes per-model metrics to `reports/metrics/<model_name>_<split_mode>.json` (e.g., `reports/metrics/bilstm_crf_inter.json`), and `build_benchmark_summary` aggregates all JSONs into `reports/benchmark_summary.csv` and `reports/benchmark_summary.json`. Per `.gitignore`, small sequence/HMM checkpoints (`< 50 MB`) are tracked at `artifacts/checkpoints/<model_name>_best_model.pt`, whereas heavy Transformer weights (`> 50 MB`: BERT, LayoutLMv3) stay out of regular Git and are distributed via Hugging Face Hub or GitHub Releases.

### Stage 3: Normalization & Dual Storage (`src/idp_analytics/storage/`)
#### Deterministic Post-Processing (`src/idp_analytics/storage/normalizer.py`)
Convert raw BIO spans into clean, queryable database values before insertion:
- **Amounts:** Strip symbols/commas (`"$1,250.50"`, `"1.250,50 EUR"`) -> `NUMERIC(12,2)` + separate ISO `currency` code (`USD`, `EUR`, `EGP`, etc.).
- **Dates:** Parse multi-format dates into ISO `YYYY-MM-DD`.
- **Entities:** Normalize whitespace, strip boilerplate labels (`"Invoice No:"`, `"Total:"`), canonicalize seller/buyer names (optional fuzzy deduplication).
- **Quality Flagging:** Compute per-field and document-level confidence scores; set `needs_review = TRUE` if confidence falls below threshold or required fields (`total_amount`, `invoice_date`) fail validation.

#### PostgreSQL Schema (`src/idp_analytics/storage/postgres/`)
Managed via SQLAlchemy + Alembic migrations, synchronized by shared `doc_id` (UUID):
- `documents`: `doc_id (PK)`, `filename`, `doc_type` (`invoice | receipt | report`), `source` (`fatura2 | upload`), `upload_timestamp`, `raw_text`, `summary`, `extraction_model`, `avg_confidence`, `needs_review`, `status`.
- `invoices`: `doc_id (PK/FK)`, `invoice_number`, `seller_name`, `seller_address`, `seller_email`, `buyer_name`, `buyer_address`, `invoice_date (DATE)`, `due_date (DATE)`, `subtotal (NUMERIC)`, `tax_amount (NUMERIC)`, `discount_amount (NUMERIC)`, `total_amount (NUMERIC)`, `currency (VARCHAR(10))`, `payment_terms (TEXT)`.
- `line_items` *(optional / Phase 2)*: `item_id (PK)`, `doc_id (FK)`, `description`, `quantity (NUMERIC)`, `unit_price (NUMERIC)`, `line_total (NUMERIC)`.
- `chat_sessions` & `chat_messages`: Store conversation history, routed intent, generated SQL, retrieved `doc_id`s, and chart JSON specs.
- **Security Role:** Provision a dedicated PostgreSQL `analytics_readonly` role with `SELECT`-only privileges for Text-to-SQL execution.

#### ChromaDB Vector Store (`src/idp_analytics/storage/chroma/`)
- Persistent ChromaDB collection (`documents_chunks`).
- **Chunking Strategy:**
  - Single-page invoices/receipts: store as 1 full-document chunk (plus structured header prefix) to preserve context.
  - Multi-page PDF reports: recursive character/semantic chunking (600–800 tokens, 100-token overlap).
- **Synchronized Metadata on Every Chunk:** `{"doc_id": str, "doc_type": str, "seller_name": str, "invoice_date": str, "total_amount": float, "currency": str}` — enabling fast metadata-filtered hybrid search.

### Stage 4: Conversational Analytics, Visualizations & Summaries (`src/idp_analytics/analytics/`)
- **LLM Abstraction Layer (`llm_client.py`):** Provider-agnostic interface (supports Gemini, OpenAI, Groq, or local Ollama/vLLM via `.env` config) with structured JSON output support.
- **3-Way Query Router (`router.py`):**
  1. `ANALYTICAL` (aggregations, totals, counts, trends, rankings, date filters) -> **Text-to-SQL Engine**.
  2. `SEMANTIC` (clauses, payment terms, explanations, report content, qualitative questions) -> **ChromaDB RAG Engine**.
  3. `HYBRID` (e.g., *"Which seller cost us the most in Q3 and what are their payment terms?"*) -> Execute **Text-to-SQL** first to retrieve target `doc_id`s + metrics -> run **ChromaDB RAG** filtered by `where={"doc_id": {"$in": doc_ids}}` -> synthesize unified answer.
- **Text-to-SQL Guardrails (`text_to_sql.py`):**
  - Inject exact PostgreSQL DDL + sample values + 5 curated few-shot SQL examples into prompt.
  - Validate AST/regex to allow strictly single `SELECT` / `WITH ... SELECT` statements.
  - Execute using the `analytics_readonly` DB user with a 5-second statement timeout.
  - Self-correction loop: if PostgreSQL returns a syntax/column error, feed the exact error back to the LLM (max 2 retries).
- **Interactive Visualization Generator (`charts.py`):**
  - Never execute arbitrary LLM-generated Python plotting code.
  - Generate a validated **Pydantic Chart Spec JSON** (`chart_type`: `bar | line | area | pie | scatter | kpi | table`, `title`, `x_column`, `y_columns`, `aggregation_note`, `data`).
  - Validate all referenced column names against the real SQL result columns; fall back cleanly to a data table if data has fewer than 2 plottable rows.
- **Document & Batch Summarizer (`summarizer.py`):**
  - Generate concise structured summaries on upload (key entities, anomalies, payment terms) and multi-document executive digests on demand.

---

## 4. Compute & Environment Strategy (Local + Kaggle + Colab)

Design all scripts and configs so code runs identically across three environments without rewriting logic:
- **Local Machine (Docker + Python + Frontend):**
  - PostgreSQL + ChromaDB via `docker-compose.yml`.
  - EDA, data preprocessing, split generation, **HMM** training (CPU, runs in seconds), FastAPI backend, frontend UI, and end-to-end integration tests on a 200-invoice local smoke subset.
- **Kaggle (GPU Notebooks — Primary Training Environment):**
  - `notebooks/02_kaggle_train_seq.ipynb` **(Completed / live on `main`):** Self-contained launcher for **BiRNN-CRF, BiLSTM-CRF, and BiGRU-CRF** using pure-Python metric export (avoids Kaggle `pandas`/`numpy.rec` crashes) and a 1-line `MODEL_NAME` swap (`bilstm_crf`, `birnn` / `birnn_crf`, `bigru_crf`). Exports `<model_name>_<split_mode>.json` + `<model_name>_best_model.pt` (`< 50 MB`, tracked in `artifacts/checkpoints/`).
  - `notebooks/03_kaggle_train_tfm.ipynb` **(Pending):** Upcoming GPU launcher for **BERT and LayoutLMv3** (`configs/models/{bert,layoutlmv3}.yaml`); export heavy Transformer checkpoints (`> 50 MB`) to Hugging Face Hub or GitHub Releases (never regular Git) and commit metrics JSONs to `reports/metrics/`.
- **Google Colab (GPU Prototyping & Batch OCR):**
  - Quick hyperparameter sweeps and GPU-accelerated batch OCR benchmarking (`PaddleOCR` / `EasyOCR`) on the FATURA2 `test` images.

---

## 5. Complete Repository Structure

```text
idp-conversational-analytics/
├── .env.example                    # DB URLs, Chroma path, LLM provider/API keys, model paths
├── .gitignore
├── README.md                       # Setup, architecture overview, benchmark results
├── plan.md                         # Master project plan & phase checklist
├── pyproject.toml                  # Python dependencies, ruff/pytest config
├── docker-compose.yml              # PostgreSQL (+ init readonly role), ChromaDB
│
├── artifacts/
│   └── checkpoints/                # Small (<50 MB) sequence/HMM *_best_model.pt tracked; >50 MB Transformer weights excluded
│
├── configs/
│   ├── base.yaml                   # Seeds, paths, device, logging
│   ├── dataset.yaml                # FATURA2 HF repo, split ratios, reading-order thresholds
│   ├── labels.json                 # Frozen BIO label2id / id2label mapping (generated in Phase 1)
│   ├── ocr.yaml                    # PaddleOCR / EasyOCR + OpenCV preprocessing settings
│   └── models/
│       ├── hmm.yaml
│       ├── rnn.yaml
│       ├── bilstm_crf.yaml         # Completed & tuned (0.9834 Micro-F1)
│       ├── bigru_crf.yaml
│       ├── bert.yaml
│       └── layoutlmv3.yaml
│
├── data/                           # Git-ignored heavy artifacts (only splits/samples tracked)
│   ├── raw/
│   ├── processed/                  # Cleaned BIO parquet files + vocabularies
│   ├── splits/
│   │   ├── splits_intra.json       # Standard split IDs
│   │   └── splits_inter.json       # Unseen-template split IDs
│   └── samples/                    # 5–10 small sample invoices/PDFs for CI & smoke tests
│
├── notebooks/
│   ├── 01_eda_fatura2.ipynb        # Class distribution, token lengths, template audit (Completed)
│   ├── 02_kaggle_train_seq.ipynb   # Kaggle launcher for BiRNN-CRF / BiLSTM-CRF / BiGRU-CRF (Completed)
│   ├── 03_kaggle_train_tfm.ipynb   # Kaggle launcher for BERT & LayoutLMv3 (Pending)
│   └── 04_colab_ocr_eval.ipynb     # Colab GPU batch OCR vs Oracle F1 benchmark (Pending)
│
├── src/
│   └── idp_analytics/
│       ├── __init__.py
│       ├── config.py               # Pydantic settings + YAML config loader
│       ├── schemas.py              # Shared Pydantic contracts (DocumentTokens, ExtractedInvoice, ChartSpec)
│       │
│       ├── data/
│       │   ├── __init__.py
│       │   ├── download.py         # Pull mathieu1256/FATURA2-invoices via HF datasets
│       │   ├── bio_converter.py    # Integer tag -> strict BIO mapping & placeholder filtering
│       │   ├── reading_order.py    # Geometric Y-line / X-sort bounding-box sorter
│       │   ├── splitter.py         # Intra-template & inter-template split generator
│       │   └── pytorch_dataset.py  # Shared PyTorch Dataset & collate_fn for RNN/LSTM/GRU/Transformers
│       │
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── router.py           # Digital PDF vs Scanned PDF/Image detector
│       │   ├── pdf_parser.py       # PyMuPDF / pdfplumber text + bbox extractor
│       │   ├── preprocessor.py     # OpenCV deskew, 300 DPI rasterization, denoise
│       │   └── ocr_engine.py       # PaddleOCR & EasyOCR unified wrapper
│       │
│       ├── models/
│       │   ├── __init__.py
│       │   ├── base.py             # BaseSequenceTagger abstract interface
│       │   ├── hmm/
│       │   │   ├── __init__.py
│       │   │   ├── features.py     # OOV lexical shape bucketing
│       │   │   └── model.py        # Supervised HMM + Viterbi decoder
│       │   ├── neural/
│       │   │   ├── __init__.py
│       │   │   ├── augmentation.py # Span-preserving chunk permutation (SpanShuffleDataset) [Completed]
│       │   │   ├── embeddings.py   # Word + Char-CNN + 16 lexical features + LayerNorm/LockedDropout [Completed]
│       │   │   ├── crf.py          # LinearChainCRF + strict IOB2 constraint masks [Completed]
│       │   │   ├── rnn.py          # BiRNN-CRF tagger (shared stack; optional no-CRF ablation) [Pending]
│       │   │   ├── bilstm_crf.py   # BiLSTM-CRF tagger + aux calibrated CE [Completed]
│       │   │   ├── bigru_crf.py    # BiGRU-CRF tagger [Pending]
│       │   │   └── trainer.py      # Shared trainer, cosine warmup, EMA, balanced weights, rare sampler [Completed]
│       │   └── transformers/
│       │       ├── __init__.py
│       │       ├── alignment.py    # First-subword BIO alignment & sliding-window merger
│       │       ├── bert_ner.py     # Text-only BERT/DistilBERT NER trainer & predictor
│       │       └── layoutlmv3.py   # Multimodal LayoutLMv3 trainer & predictor
│       │
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── metrics.py          # seqeval strict entity F1, per-class F1, exact match, latency
│       │   ├── benchmark.py        # Unified runner across all 5 architectures
│       │   └── ocr_degradation.py  # Oracle tokens vs live OCR F1 comparison
│       │
│       ├── storage/
│       │   ├── __init__.py
│       │   ├── normalizer.py       # Currency, date, vendor normalization & confidence flags
│       │   ├── postgres/
│       │   │   ├── __init__.py
│       │   │   ├── database.py     # Engine, session factory, readonly engine
│       │   │   ├── models.py       # SQLAlchemy ORM models (documents, invoices, line_items, chat)
│       │   │   └── repository.py   # CRUD + batch ingestion helpers
│       │   └── chroma/
│       │       ├── __init__.py
│       │       ├── chunker.py      # Single-page invoice vs multi-page report chunker
│       │       └── vector_store.py # ChromaDB indexing & metadata-filtered retrieval
│       │
│       ├── analytics/
│       │   ├── __init__.py
│       │   ├── llm_client.py       # Provider-agnostic LLM client (structured outputs)
│       │   ├── router.py           # Analytical / Semantic / Hybrid query classifier
│       │   ├── text_to_sql.py      # DDL-grounded SQL gen, read-only guard, 2-retry fixer
│       │   ├── rag.py              # ChromaDB retrieval + citation-backed QA
│       │   ├── hybrid.py           # SQL -> doc_id filter -> ChromaDB RAG orchestrator
│       │   ├── charts.py           # Validated ChartSpec JSON generator
│       │   └── summarizer.py       # Single-document & batch executive summarizer
│       │
│       └── api/
│           ├── __init__.py
│           ├── main.py             # FastAPI app entrypoint & CORS/lifespan
│           ├── routes_documents.py # Upload, OCR+NER pipeline trigger, human-in-the-loop edit
│           ├── routes_analytics.py # Chat endpoint (Router + SQL + RAG + ChartSpec)
│           └── routes_benchmarks.py# Serve model comparison metrics & OCR degradation stats
│
├── frontend/                       # Next.js (TypeScript) + Tailwind + Recharts/Plotly UI
│   ├── src/
│   │   ├── app/
│   │   │   ├── upload/
│   │   │   ├── chat/
│   │   │   └── benchmarks/
│   │   ├── components/
│   │   └── lib/
│
├── scripts/
│   ├── init_postgres.sql           # Creates tables + analytics_readonly SELECT-only role
│   ├── prepare_data.py             # End-to-end FATURA2 download, BIO map, reading sort, splits [Completed]
│   ├── train.py                    # CLI entrypoint: python scripts/train.py --model hmm|birnn|bilstm_crf|bigru_crf|bert|layoutlmv3
│   ├── evaluate_all.py             # Generates benchmark_summary.csv & comparison plots
│   └── seed_local_db.py            # Loads N processed FATURA2 invoices into Postgres + ChromaDB
│
├── tests/
│   ├── __init__.py
│   ├── unit/                       # Reading order, BIO alignment, loaders, CRF/neural/eval tests
│   └── integration/                # Upload -> Postgres+Chroma sync -> Hybrid chat query
│
└── reports/
    ├── benchmark_summary.csv       # Consolidated multi-model comparison table [Auto-updated]
    ├── benchmark_summary.json      # Consolidated multi-model comparison JSON [Auto-updated]
    ├── fatura2_eda_audit.json      # Ground-truth dataset audit [Completed]
    ├── metrics/                    # Per-model <model_name>_<split_mode>.json reports
    └── figures/                    # EDA plots, audit_overlays/, and benchmark comparison figures
```

---

## 6. Phased Implementation Roadmap

Build strictly in phases so every interface is verified before scaling up:

- [x] **Phase 0 — Repo & Infrastructure Bootstrap:** Write `plan.md`, scaffold repository structure, create `pyproject.toml`, `.env.example`, `.gitignore`, `docker-compose.yml` (PostgreSQL + `analytics_readonly` role + ChromaDB), `scripts/init_postgres.sql`, base YAML configs, and `src/idp_analytics/schemas.py`.
- [x] **Phase 1 — EDA & Frozen Data Contract:** Run `01_eda_fatura2.ipynb` to audit classes, token lengths, `"table"`/`"logo"` placeholders, and template distributions; generate `reports/fatura2_eda_audit.json` + `reports/figures/audit_overlays/`. Implement `bio_converter.py`, `reading_order.py`, `splitter.py`, `pytorch_dataset.py` (`Vocabulary`, `InvoiceSequenceDataset`, `LayoutLMv3RawDataset`, `load_text_split`, `compute_class_weights`), and freeze `configs/labels.json` + `splits_intra.json` / `splits_inter.json`.
- [ ] **Phase 2 — Ingestion & OCR Pipeline:** Build digital PDF parser + OpenCV preprocessor + PaddleOCR/EasyOCR wrapper returning the exact `DocumentTokens` schema. Add unit tests verifying reading-order stability.
- [ ] **Phase 3 — 5-Model NLP Benchmark:**
  - [x] Implement shared `BaseSequenceTagger` (`base.py`), strict `seqeval` evaluation harness (`evaluation/metrics.py`: `evaluate_bio_predictions`, `save_metrics_report`, `build_benchmark_summary`), shared PyTorch neural stack (`embeddings.py`, `crf.py`, `augmentation.py`, `trainer.py`), `scripts/train.py`, and `notebooks/02_kaggle_train_seq.ipynb`.
  - [x] Implement and train **BiLSTM-CRF** (`bilstm_crf`) on Kaggle GPU (`inter/test`: `Micro-F1: 0.9834`, `Support-Filtered Macro-F1: 0.9852`, `Exact-Match Doc Accuracy: 90.50%`, `17.57 MB` checkpoint saved at `artifacts/checkpoints/bilstm_crf_best_model.pt`).
  - [ ] Implement and evaluate **HMM** (`hmm`) locally first to benchmark the statistical baseline.
  - [ ] Implement and train **BiRNN-CRF** (`birnn` / `birnn_crf`, sharing `LinearChainCRF` + neural stack; optional no-CRF ablation) and **BiGRU-CRF** (`bigru_crf`) on Kaggle GPUs.
  - [ ] Implement **BERT/DistilBERT** (`bert`, subword alignment) and **LayoutLMv3** (`layoutlmv3`, 2D bboxes + image) plus `notebooks/03_kaggle_train_tfm.ipynb` and train on Kaggle GPUs (host `> 50 MB` checkpoints on Hugging Face Hub or GitHub Releases).
  - [ ] Run `evaluate_all.py` + Colab OCR-degradation benchmark (`04_colab_ocr_eval.ipynb`).
- [ ] **Phase 4 — Normalization & Dual Storage:** Build `normalizer.py`, PostgreSQL ORM/repository, ChromaDB chunker/indexer, and `scripts/seed_local_db.py` to populate a local 200-invoice test database + vector store.
- [ ] **Phase 5 — Conversational Analytics Engine:** Implement `llm_client.py`, 3-way `router.py`, `text_to_sql.py` (with read-only guard + 2-retry loop), `rag.py`, `hybrid.py`, `charts.py` (validated JSON specs), and `summarizer.py`. Test on a 30-query golden QA set (10 Analytical, 10 Semantic, 10 Hybrid).
- [ ] **Phase 6 — FastAPI Backend & Frontend UI:** Wire upload, bounding-box inspection/correction (`needs_review`), chat + interactive charts + SQL/citation drawer, and the 5-model benchmark dashboard.

---

## 7. Engineering Guardrails & Non-Negotiables

1. **Zero Data Leakage:** All five models must train/validate/test on the exact same `splits_*.json` files; never fit vocabularies, scalers, samplers, class weights, or HMM statistics on validation/test splits.
2. **Strict Entity-Level Scoring:** Always report `seqeval` strict entity-level Precision, Recall, Micro-F1, Macro-F1, and support-filtered Macro-F1 (`mode="strict"`, `scheme=IOB2`) via `evaluation/metrics.py`; never pass subword-level predictions directly to `seqeval` without reconstructing word boundaries.
3. **Read-Only SQL Safety:** The Text-to-SQL engine must ONLY connect with the PostgreSQL `analytics_readonly` user and reject any non-`SELECT` statement before execution.
4. **No Arbitrary Code Execution for Charts:** Charts must be rendered deterministically on the frontend from validated JSON `ChartSpec` schemas—never `exec()` LLM-generated Matplotlib/Python code.
5. **Reproducibility & Artifact Hygiene:** Pin random seeds (`42`) across Python, NumPy, and PyTorch, log every model's config YAML alongside its checkpoint and `reports/metrics/<model_name>_<split_mode>.json`, track only small (`< 50 MB`) checkpoints in `artifacts/checkpoints/<model_name>_best_model.pt`, and keep raw/processed data plus heavy (`> 50 MB`) Transformer weights out of regular Git.
