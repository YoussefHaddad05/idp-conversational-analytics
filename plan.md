# Project Master Plan: DocuMind AI — Intelligent Document Processing & Conversational Analytics

> ## Team Status & Start Here
> **Current State (`main`):**
> - **WildReceipt migration is complete and verified end-to-end:** `1,014` train / `253` val / `472` official test, `25` values-only IOB2 labels, `max_tokens = 229`, `0` invalid BIO docs, and `77` passing unit tests.
> - **Archived FATURA2 benchmark:** Permanently preserved at Git tag **`archive/fatura2-v1`** for comparison in the final report.
> - **4 of 6 models are trained, tuned, and locked on `main`** (verified `0.00e+00` CPU reload drift across the 3 sequence baselines; LayoutLMv3 verified with local CPU probe):
>   - **HMM (`hmm`):** `0.8154` Micro-F1 / `0.7452` SF-Macro-F1 / `4.03%` Exact Doc Acc (`48,764` params, `1.29 ms/doc`, `0.19 MB`, `context_words=3` lookahead state splitting)
>   - **BiRNN-CRF (`birnn_crf`):** `0.9067` Micro-F1 / `0.8694` SF-Macro-F1 / `12.50%` Exact Doc Acc (`1.02M` params, `14.62 ms/doc`, `3.98 MB`)
>   - **BiLSTM-CRF (`bilstm_crf`):** `0.9168` Micro-F1 / `0.8802` SF-Macro-F1 / `15.25%` Exact Doc Acc (`2.39M` params, `13.88 ms/doc`, `9.20 MB`)
>   - **LayoutLMv3 (`layoutlmv3`):** `0.9446` Micro-F1 / `0.8877` SF-Macro-F1 / `25.85%` Exact Doc Acc (`125.9M` params, `93.93 ms/doc` on T4 GPU, `480.4 MB` weights stored externally / gitignored; improves `11/12` entities over BiLSTM-CRF with rare `TIPS` (`n=29`) as lone outlier)
>
> **Start Working Now:**
> ```bash
> git checkout main && git pull
> git checkout -b feat/wildreceipt-<your-model>
> python scripts/prepare_data.py
> ```
>
> **Teammate Readiness (4 of 6 Locked; Remaining: `bigru_crf`, `bert`):**
> | Owner & Models | Status | Where to Start & Notes |
> |---|---|---|
> | **Marwan** (`hmm`, `birnn_crf`) | **Completed & merged (`PR #5`)** | Both `hmm` (`0.8154 / 0.7452`) and `birnn_crf` (`0.9067 / 0.8694`) are locked on `main` (`artifacts/checkpoints/`, `reports/metrics/`). |
> | **Youssef** (`bigru_crf`, `bert`) | **`bigru_crf` & `03_kaggle_train_tfm.ipynb` ready; `bert` spec frozen** | Run `bigru_crf` via `configs/models/bigru_crf.yaml`, `scripts/kaggle_bigru.py`, and `notebooks/02_kaggle_train_seq.ipynb`. For `bert`, first-subword `-100` alignment is frozen in Section 4 (`max_tokens = 229`, zero truncation); `notebooks/03_kaggle_train_tfm.ipynb` (`MODEL_NAME = "bert"`) is ready on `main`. |
> | **Haddad** (`bilstm_crf`, `layoutlmv3`) | **Completed (`bilstm_crf` & `layoutlmv3`)** | Both `bilstm_crf` (`0.9168 / 0.8802`) and `layoutlmv3` (`0.9446 / 0.8877`) are locked on `main`; moving to Phase 4 PostgreSQL + ChromaDB next. |
>
> **Tuning Tip (`bigru_crf`):** Use the locked `configs/models/bilstm_crf.yaml` (`hidden_dim: 192`, `dropout: 0.35`, `word_dropout: 0.15`, `lr: 0.0015`, `ema_decay: 0.99`, `lowercase_words: true`) as your reference starting point when tuning on `val`.

You are acting as a Principal ML/NLP Engineer and Full-Stack Data Architect helping build a production-grade, academically rigorous repository from scratch. Follow every architectural requirement, data contract, benchmark guardrail, and repository layout rule defined below.

---

## 1. Project Overview & Core Objective

**Project Title:** Intelligent Document Processing (IDP) and Conversational Analytics Platform  
**Repository Name:** `idp-conversational-analytics`

Build an end-to-end system that converts unstructured documents (scanned receipts, invoices, digital PDFs, and financial reports) into structured relational records and searchable semantic embeddings, benchmarks **6 NLP sequence-labeling models** on automated information extraction, and provides an interactive conversational analytics assistant powered by **Hybrid Routing (Text-to-SQL + RAG)**, **automated interactive visualizations**, and **document summarization**.

### Core Deliverables
1. **Hybrid Document Ingestion & OCR Pipeline:** Direct WildReceipt dataset ingestion for training/benchmarking, plus live digital PDF parsing and OCR extraction for user-uploaded scans/photos.
2. **6-Model NLP Information Extraction Benchmark:** Controlled, apples-to-apples training and evaluation of **HMM**, **BiRNN-CRF**, **BiLSTM-CRF**, **BiGRU-CRF**, **BERT**, and **LayoutLMv3** on the exact same `official` WildReceipt splits and entity-level metrics.
3. **Deterministic Normalization & Dual Storage Layer:**
   - **PostgreSQL** for normalized, queryable receipt/invoice headers and itemized `line_items`.
   - **ChromaDB** for chunked document embeddings with synchronized metadata.
4. **Conversational Analytics Engine:** A 3-way intent router (**Analytical** -> Text-to-SQL, **Semantic** -> RAG, **Hybrid** -> SQL-to-filtered-RAG) with SQL guardrails, self-correction loops, and cited answers.
5. **Interactive Visualization & Summarization Layer:** Structured JSON chart specs rendered interactively on the frontend, plus concise document/batch summaries and financial anomaly flags.
6. **Full-Stack Web Application:** Upload documents, inspect/correct extracted fields (human-in-the-loop review), compare model benchmark results, and chat with documents.

---

## 2. Dataset & Frozen Data Contract (WildReceipt)

> **Migration & Archive Note (`archive/fatura2-v1`):**
> - The team initially completed Phase 1 and neural CRF prototyping on synthetic `mathieu1256/FATURA2-invoices`, preserved permanently at Git tag **`archive/fatura2-v1`** (`HMM: 0.8947`, `BiLSTM-CRF: 0.9834`, `BiRNN-CRF: 0.9976` Micro-F1) for comparison in the final report.
> - Forensic auditing revealed FATURA2 had deterministic keyword triggers inside `B-*` entity spans (~87.5% of `B-*` occurrences), causing 1D text models to saturate at 98.3%–99.8% and leaving zero headroom for `LayoutLMv3` to show 2D spatial layout gains.
> - FATURA2 also lacked `subtotal`, `tax_amount`, and `line_items` NER annotations required for real receipt analytics in Phases 4–6.
> - Migrating to real-world photographed **WildReceipt** solves keyword saturation, gives all 6 models meaningful accuracy separation, and populates full receipt + line-item schemas.

### Official Ground-Truth Contract (`reports/wildreceipt_eda_audit.json`)
- **Source Dataset:** Official OpenMMLab **WildReceipt** (`https://download.openmmlab.com/mmocr/data/wildreceipt.tar`), cached/extracted locally into `data/raw/wildreceipt/`.
- **Exact Dataset & Split Counts (`data/processed/splits_wildreceipt.json`, `split_mode = "official"`, `seed = 42`):**
  - **`train`**: **`1,014`** receipts (`40,033` tokens; length `min=8`, `p50=35`, `p95=71`, `max=229`) — 80% stratified split of `train.txt` (`1,267` docs), stratified on rare entities (`TIPS`, `PROD_QUANTITY`, `TEL`, `SUBTOTAL`).
  - **`val`**: **`253`** receipts (`9,503` tokens; length `min=12`, `p50=35`, `p95=65`, `max=170`) — 20% stratified split of `train.txt`.
  - **`test`**: **`472`** receipts (`18,278` tokens; length `min=12`, `p50=35`, `p95=69`, `max=196`) — untouched official `test.txt`.
  - **Sequence Length & Hygiene Checks:** `max_tokens_overall = 229` (**`0` docs exceed 512 tokens**, so zero truncation needed for BERT/LayoutLMv3), **`0` invalid BIO docs**, **`0` invalid bounding boxes**, and **`0` split overlaps**.
- **25 Values-Only IOB2 Labels (`configs/labels.json`):**
  - Drop `Ignore` (`label == 0`), empty transcripts, and `"*"` placeholders (`drop_tokens`); collapse 8-point quads `[x1, y1, ..., x4, y4]` into axis-aligned `[x0, y0, x1, y1]` clamped to actual raw PIL `(width, height)`, then normalize to `[0, 1000]`.
  - Map `Others` (`25`) and all 12 `*_key` classes (`Store_name_key`, `Total_key`, `Date_key`, etc.) to **`"O"` (`0`)** so header keywords serve as external context rather than trivial inside-span triggers.
  - Retain the **12 active value entity types** (`0` zero-support classes across `train`, `val`, and `test`):
    `STORE_NAME`, `STORE_ADDR`, `TEL`, `DATE`, `TIME`, `PROD_ITEM`, `PROD_QUANTITY`, `PROD_PRICE`, `SUBTOTAL`, `TAX`, `TIPS`, `TOTAL`.
  - **Box-Boundary BIO + Reading Order Rule:** `sort_reading_order(...)` runs at the **box level first** (using coordinates only, `line_y_tolerance = 12`). `expand_boxes_to_word_bio(...)` then splits each box on whitespace and assigns `B-<ENTITY>` to word `0` of that box and `I-<ENTITY>` to words `1..k-1` inside the same box—**never** merging adjacent same-class boxes (e.g., stacked `PROD_ITEM` or `PROD_PRICE` lines stay separate spans).

---

## 3. Environment Setup & Canonical Data Loaders

After running the **Start Here** git + `prepare_data.py` commands above:

```bash
pip install -e ".[dev,ml]"
python -m pytest -v && python -m ruff check .
```

### Canonical Data Loading Snippets (Zero-Leakage)
```python
from idp_analytics.data import (
    InvoiceSequenceDataset,
    LayoutLMv3RawDataset,
    Vocabulary,
    collate_sequence_batch,
    load_labels_json,
    load_text_split,
)

# 1. Text + bbox splits for HMM, RNN/LSTM/GRU, and BERT
tr_ids, tr_toks, tr_boxes, tr_tags, tr_y = load_text_split("train", split_mode="official")
va_ids, va_toks, va_boxes, va_tags, va_y = load_text_split("val", split_mode="official")
te_ids, te_toks, te_boxes, te_tags, te_y = load_text_split("test", split_mode="official")
labels_cfg = load_labels_json()  # 25 contiguous labels (O + B/I x 12 entities)

# 2. Fit vocabulary strictly on training tokens (never val/test)
vocab = Vocabulary.from_parquet("data/processed/train.parquet", min_freq=2)
train_ds = InvoiceSequenceDataset(tr_toks, tr_y, vocab=vocab, sample_ids=tr_ids)

# 3. Multimodal LayoutLMv3 raw items (joined with receipt PIL image)
lvm_train = LayoutLMv3RawDataset(split_name="train", split_mode="official")
```

---

## 4. System Architecture (4 Stages)

### Stage 1: Hybrid Ingestion & OCR (`src/idp_analytics/ingestion/`)
- **Training Mode:** Reads aligned `(image_path, tokens, bboxes, bio_tags)` directly from `data/processed/{train,val,test}.parquet` and `data/raw/wildreceipt/`.
- **Live Upload Mode (PDFs, PNG, JPG):**
  1. Detect whether a PDF contains an embedded selectable text layer (`PyMuPDF` / `pdfplumber`).
  2. **Digital PDF:** Extract word-level text and bounding boxes directly (zero OCR noise).
  3. **Scanned PDF / Image:** Apply OpenCV preprocessing (300 DPI rasterization, deskewing, adaptive contrast/denoising) -> run **PaddleOCR** (primary) or **EasyOCR** (configurable fallback) -> extract `(tokens, bboxes, ocr_confidences)`.
  4. Pass all outputs through the shared `sort_reading_order` and normalize to `DocumentTokens`.
- **OCR Impact Evaluation Mode:** Evaluate the best model on `test` twice—(a) ground-truth `tokens` (oracle) and (b) live OCR extracted from `image_path` receipts—to measure real-world OCR F1 degradation.

### Stage 2: NLP Information Extraction & 6-Model Benchmark (`src/idp_analytics/models/`, `src/idp_analytics/evaluation/`)
All 6 models MUST implement `BaseSequenceTagger` (`fit`, `predict`, `save`, `load` in `src/idp_analytics/models/base.py`), output word-level IOB2 strings, and evaluate strictly on `split_mode="official"` (`472` test receipts) via `evaluate_bio_predictions` + `save_metrics_report` -> `reports/metrics/<model_name>_official.json`, then rebuild `reports/benchmark_summary.{csv,json}` via `build_benchmark_summary()`.

1. **HMM (`hmm`, Owner: Marwan) — *Completed* (`src/idp_analytics/models/hmm/`):**
   - First-order supervised HMM with Viterbi decoding, receipt lexical shape buckets (`[NUM]`, `[INT]`, `[LONG_INT]`, `[QUANTITY]`, `[TIME]`, `[DATE]`, `[CURRENCY]`, `[PHONE]`, `[EMAIL]`, `[URL]`, `[MIXED_ALNUM]`), and `context_words=3` lookahead `"O>"` state splitting (`configs/models/hmm.yaml`: `min_count: 2`, `lowercase: true`, `transition_alpha: 1.0`, `emission_alpha: 0.01`).
   - **Verified WildReceipt `official/test` Result (`reports/metrics/hmm_official.json`):** `Micro-F1: 0.8154`, `Support-Filtered Macro-F1: 0.7452`, `Exact-Match Doc Accuracy: 4.03%`, `48,764` params, `0.19 MB` checkpoint (`artifacts/checkpoints/hmm_best_model.pt`), `1.29 ms/doc` avg latency.
2. **BiRNN-CRF (`birnn_crf`, Owner: Marwan) — *Completed* (`src/idp_analytics/models/neural/rnn.py`):**
   - Bidirectional Vanilla `tanh` RNN sharing `WordCharEmbedding`, `LinearChainCRF` (strict IOB2 constraints), `LayerNorm`/`LockedDropout`, and `NeuralSequenceTrainer` (`configs/models/birnn_crf.yaml`: `hidden_dim: 192`, `dropout: 0.35`, `word_dropout: 0.15`, `lr: 0.0015`, `ema_decay: 0.99`, `lowercase_words: true`).
   - **Verified WildReceipt `official/test` Result (`reports/metrics/birnn_crf_official.json`):** `Micro-F1: 0.9067`, `Support-Filtered Macro-F1: 0.8694`, `Exact-Match Doc Accuracy: 12.50%`, `1,017,308` (`1.02M`) params, `3.98 MB` checkpoint (`artifacts/checkpoints/birnn_crf_best_model.pt`), `14.62 ms/doc` avg latency (`val_sf_macro_f1 = 0.8836` at epoch 26).
3. **BiLSTM-CRF (`bilstm_crf`, Owner: Haddad) — *Completed* (`src/idp_analytics/models/neural/bilstm_crf.py`):**
   - Shared neural stack (`WordCharEmbedding`, multi-kernel Char-CNN `[2, 3, 4, 5]`, 16 lexical features, `word_dropout=0.15`, `LayerNorm`, `LockedDropout`, strict IOB2 `LinearChainCRF`, joint CRF + aux calibrated CE, `ModelEMA`).
   - Tuned winner config (`configs/models/bilstm_crf.yaml`): `hidden_dim: 192`, `dropout: 0.35`, `word_dropout: 0.15`, `batch_size: 16`, `lr: 0.0015`, `weight_decay: 0.001`, `ema_decay: 0.99`, `max_epochs: 50`, `patience: 10`, `lowercase_words: true`, `span_shuffle_prob: 0.0`.
   - **Verified WildReceipt `official/test` Result (`reports/metrics/bilstm_crf_official.json`):** `Micro-F1: 0.9168`, `Support-Filtered Macro-F1: 0.8802`, `Exact-Match Doc Accuracy: 15.25%`, `2,385,884` params, `9.20 MB` checkpoint (`artifacts/checkpoints/bilstm_crf_best_model.pt`), `13.88 ms/doc` avg latency (`val_sf_macro_f1 = 0.8889` at epoch 29).
4. **BiGRU-CRF (`bigru_crf`, Owner: Youssef) — `src/idp_analytics/models/neural/bigru_crf.py`:**
   - Bidirectional GRU on the identical shared neural stack (`configs/models/bigru_crf.yaml`) for a controlled cell/parameter/speed/F1 comparison; includes CLI/Kaggle helper `scripts/kaggle_bigru.py`.
   - **Kaggle Training Workflow for Models 2–4:** Run `notebooks/02_kaggle_train_seq.ipynb` (`SPLIT_MODE = "official"`), setting `MODEL_NAME` (`birnn_crf`, `bilstm_crf`, or `bigru_crf`) and `BRANCH` (to your feature branch when training before PR merge). `scripts/train.py` writes raw run checkpoints to `checkpoints/<model_name>/best_model.pt` (git-ignored) and the notebook exports `<model_name>_official.json` + `<model_name>_best_model.pt` (`< 50 MB`); copy/commit those into `reports/metrics/` and `artifacts/checkpoints/<model_name>_best_model.pt`.
5. **Text-Only Transformer (`bert`, Owner: Youssef) — `src/idp_analytics/models/transformers/`:**
   - `bert-base-uncased` / `distilbert-base-uncased` with first-subword BIO label alignment (`-100` on continuation subwords) merged back cleanly to word-level BIO tag sequences before calling `evaluate_bio_predictions`.
   - No chunk truncation required on WildReceipt (`max_tokens = 229 <= 512`), though helper should still safely guard `max_length=512` for arbitrary uploads.
6. **Layout-Aware Transformer (`layoutlmv3`, Owner: Haddad) — *Completed* (`src/idp_analytics/models/transformers/layoutlmv3.py`):**
   - Multimodal `microsoft/layoutlmv3-base` (`LayoutLMv3Processor(..., apply_ocr=False)`) consuming `(tokens + [0, 1000] bboxes + RGB PIL image)` with sliding-window subword chunking (`max_length=512`, `stride=128`), first-subword `-100` alignment, and Kaggle GPU training via `notebooks/03_kaggle_train_tfm.ipynb` (`configs/models/layoutlmv3.yaml`).
   - **Verified WildReceipt `official/test` Result (`reports/metrics/layoutlmv3_official.json`):** `Micro-F1: 0.9446`, `Support-Filtered Macro-F1: 0.8877`, `Exact-Match Doc Accuracy: 25.85%`, `125.9M` (`125,936,793`) params, `93.93 ms/doc` avg latency (T4 GPU), `480.4 MB` weights (stored externally / gitignored under `artifacts/checkpoints/layoutlmv3/`). Improves `11/12` entities over BiLSTM-CRF, with rare `TIPS` (`n=29`) as the lone outlier.
   - Use `notebooks/03_kaggle_train_tfm.ipynb` (`MODEL_NAME = "bert"`) to train BERT cleanly as well; keep `> 50 MB` Transformer weights out of regular Git and commit only `reports/metrics/{bert,layoutlmv3}_official.json`.

#### Unified Evaluation Metrics (`src/idp_analytics/evaluation/`) — *Completed (`metrics.py` & `base.py`)*
- **Primary:** Strict entity-level Precision, Recall, Micro-F1, Macro-F1, and **support-filtered Macro-F1** via `seqeval` (`mode="strict"`, `scheme=IOB2`) — never raw token accuracy.
- **Class Imbalance Mitigation:** `compute_balanced_class_weights`, `build_rare_entity_sample_weights` + `WeightedRandomSampler`, and `aux_ce_weight` / `aux_ce_label_smoothing` (protecting minority entities like `TIPS` and `PROD_QUANTITY`).
- **Operational Metrics:** `exact_match_doc_accuracy`, `avg_latency_ms`, `p95_latency_ms`, `param_count`, `checkpoint_size_mb`.

### Stage 3: Normalization & Dual Storage (`src/idp_analytics/storage/`)
#### Deterministic Post-Processing (`src/idp_analytics/storage/normalizer.py`)
Convert raw BIO spans from all 12 WildReceipt value entities into clean database records:
- **Amounts:** Strip symbols/commas (`"$18.45"`, `"4.50 EUR"`) -> `NUMERIC(12,2)` (`subtotal`, `tax_amount`, `tip_amount`, `total_amount`) + separate `currency` code (`USD`, `EUR`, `GBP`, etc.).
- **Dates & Times:** Parse multi-format dates into ISO `YYYY-MM-DD` (`invoice_date`) and normalize `receipt_time`.
- **Entities & Line-Item Pairing:** Normalize whitespace and canonicalize `seller_name` (`STORE_NAME`), `seller_address` (`STORE_ADDR`), `seller_phone` (`TEL`). Pair `PROD_ITEM`, `PROD_QUANTITY`, and `PROD_PRICE` spans geometrically by Y-center row proximity to populate `line_items` (`description`, `quantity`, `unit_price`, `line_total`).
- **Quality & Anomaly Flagging:** Compute per-field and document-level confidence scores; set `needs_review = TRUE` if confidence falls below threshold, required totals/dates are missing, or arithmetic reconciliation fails (`SUM(line_items.line_total) != subtotal` or `subtotal + tax_amount + tip_amount != total_amount`).

#### PostgreSQL Schema (`src/idp_analytics/storage/postgres/` & `scripts/init_postgres.sql`)
Provisioned via `docker-compose.yml` + `scripts/init_postgres.sql`:
- `documents`: `doc_id (PK)`, `filename`, `doc_type` (`invoice | receipt | report`, default `'receipt'`), `source` (`'wildreceipt' | 'upload'`), `upload_timestamp`, `raw_text`, `summary`, `extraction_model`, `avg_confidence`, `needs_review`, `status`.
- `invoices`: `doc_id (PK/FK)`, `invoice_number`, `seller_name`, `seller_address`, `seller_phone`, `seller_email`, `buyer_name`, `buyer_address`, `invoice_date (DATE)`, `due_date (DATE)`, `receipt_time (VARCHAR(32))`, `subtotal (NUMERIC)`, `tax_amount (NUMERIC)`, `tip_amount (NUMERIC)`, `discount_amount (NUMERIC)`, `total_amount (NUMERIC)`, `currency (VARCHAR(10))`, `payment_terms (TEXT)`.
- `line_items`: `item_id (PK)`, `doc_id (FK)`, `description`, `quantity (NUMERIC)`, `unit_price (NUMERIC)`, `line_total (NUMERIC)`.
- `chat_sessions` & `chat_messages`: Conversation history, routed intent, SQL, retrieved `doc_id`s, and `chart_spec` JSON.
- **Security Role:** `analytics_readonly` with strict `SELECT`-only privileges and `statement_timeout = '5000ms'`.

#### ChromaDB Vector Store (`src/idp_analytics/storage/chroma/`)
- Persistent ChromaDB collection (`documents_chunks`).
- **Chunking Strategy:** Single-page receipts/invoices stored as 1 full-document chunk; multi-page PDF reports split cleanly (600–800 tokens, 100-token overlap).
- **Synchronized Metadata:** `{"doc_id": str, "doc_type": str, "seller_name": str, "invoice_date": str, "total_amount": float, "tax_amount": float, "tip_amount": float, "currency": str}` for metadata-filtered hybrid search.

### Stage 4: Conversational Analytics, Visualizations & Summaries (`src/idp_analytics/analytics/`)
- **LLM Client (`llm_client.py`):** Provider-agnostic structured JSON client (Gemini, OpenAI, Groq, Ollama via `.env`).
- **3-Way Router (`router.py`):** `ANALYTICAL` (Text-to-SQL), `SEMANTIC` (ChromaDB RAG), `HYBRID` (SQL -> filtered `doc_id` RAG -> unified answer). Supports spend trends by store/item, tip/tax ratios, and anomaly/reconciliation discrepancy queries.
- **Text-to-SQL Guardrails (`text_to_sql.py`):** Single `SELECT` / `WITH ... SELECT` validation, `analytics_readonly` connection, max 2 self-correction retries.
- **Visualization Generator (`charts.py`):** Validated Pydantic `ChartSpec` JSON (`bar | line | area | pie | scatter | kpi | table`) checked against real SQL columns—never executes arbitrary LLM Python plotting code.
- **Summarizer (`summarizer.py`):** Single-document and batch digests highlighting merchant, line-item count, tax/tip totals, and reconciliation anomalies.

---

## 5. Repository Layout

```text
idp-conversational-analytics/
├── .env.example
├── .gitignore
├── README.md
├── plan.md
├── pyproject.toml
├── docker-compose.yml
├── artifacts/
│   └── checkpoints/                # Tracked (<50 MB): {hmm,birnn_crf,bilstm_crf,bigru_crf}_best_model.pt
├── configs/
│   ├── base.yaml
│   ├── dataset.yaml                # Official WildReceipt tar URL, split ratios, 26->25 mapping
│   ├── labels.json                 # Frozen 25 values-only IOB2 labels (O + 12 entities)
│   └── models/
│       ├── hmm.yaml                # Completed & tuned (min_count: 2, context_words: 3, 0.8154 Micro-F1)
│       ├── birnn_crf.yaml          # Completed & tuned (hidden_dim: 192, lowercase_words: true, 0.9067 Micro-F1)
│       ├── bilstm_crf.yaml         # Completed & tuned (hidden_dim: 192, lowercase_words: true, 0.9168 Micro-F1)
│       ├── bigru_crf.yaml          # Ready for Youssef (batch_size: 16, hidden_dim: 128, split_mode: official)
│       ├── bert.yaml               # Pending (Phase 3)
│       └── layoutlmv3.yaml         # Completed (`microsoft/layoutlmv3-base`, 0.9446 Micro-F1)
├── data/
│   ├── raw/wildreceipt/            # Git-ignored extracted wildreceipt.tar (train.txt, test.txt, image_files/)
│   ├── processed/
│   │   ├── splits_wildreceipt.json # Tracked canonical official splits (1014 / 253 / 472)
│   │   └── *.parquet               # Git-ignored train/val/test/wildreceipt_all parquets
│   └── samples/
├── notebooks/
│   ├── 01_eda_wildreceipt.ipynb    # Reproducible WildReceipt EDA summary
│   ├── 02_kaggle_train_seq.ipynb   # Kaggle launcher for birnn_crf / bilstm_crf / bigru_crf
│   ├── 03_kaggle_train_tfm.ipynb   # Shared Kaggle launcher for layoutlmv3 & bert (`MODEL_NAME` toggle)
│   └── 04_colab_ocr_eval.ipynb     # Upcoming Colab GPU OCR vs Oracle F1 benchmark
├── src/idp_analytics/
│   ├── config.py
│   ├── schemas.py                  # DocumentTokens, ExtractedInvoice, ChartSpec, etc.
│   ├── data/
│   │   ├── download.py             # Official wildreceipt.tar download, quad collapse, JSONL parser
│   │   ├── bio_converter.py        # Box-boundary word BIO expansion & IOB2 validator
│   │   ├── reading_order.py        # Box-level Y/X deterministic sorter & [0, 1000] normalizer
│   │   ├── splitter.py             # Stratified train/val + official test split builder
│   │   ├── audit.py                # Generates reports/wildreceipt_eda_audit.json & overlay PNGs
│   │   └── pytorch_dataset.py      # Vocabulary, InvoiceSequenceDataset, LayoutLMv3RawDataset, class weights
│   ├── models/
│   │   ├── base.py                 # BaseSequenceTagger interface
│   │   ├── hmm/                    # HMMTagger + lexical shape buckets
│   │   ├── neural/                 # WordCharEmbedding, LinearChainCRF, BiRNNCRF, BiLSTMCRF, BiGRUCRF, Trainer
│   │   └── transformers/           # Completed: layoutlmv3.py; Pending: bert_ner.py
│   ├── evaluation/metrics.py       # Strict seqeval evaluation & benchmark_summary builder
│   ├── ingestion/                  # Pending Phase 2
│   ├── storage/                    # Pending Phase 4
│   ├── analytics/                  # Pending Phase 5
│   └── api/                        # Pending Phase 6
├── scripts/
│   ├── init_postgres.sql           # Core DDL (incl. tip_amount, receipt_time, seller_phone) + readonly role
│   ├── prepare_data.py             # End-to-end WildReceipt download, BIO expansion, splits, Parquets, audit
│   ├── train.py                    # CLI: hmm | birnn_crf | bilstm_crf | bigru_crf | layoutlmv3 (split: official)
│   └── kaggle_bigru.py             # Standalone Kaggle/CLI runner for bigru_crf
├── tests/unit/                     # 77 fast isolated unit tests covering WildReceipt prep, HMM, CRFs, LayoutLMv3, eval
└── reports/
    ├── wildreceipt_eda_audit.json  # Tracked WildReceipt audit [Completed]
    ├── figures/audit_overlays/     # Annotated WildReceipt overlay PNGs [Completed]
    ├── metrics/                    # Canonical <model_name>_official.json reports
    └── benchmark_summary.{csv,json}# Auto-generated 6-model comparison table
```

---

## 6. Phased Implementation Checklist

- [x] **Phase 0 — Repo & Infrastructure Bootstrap:** Repository scaffold, `pyproject.toml`, `docker-compose.yml` (PostgreSQL + `analytics_readonly` + ChromaDB), `scripts/init_postgres.sql`, YAML configs, and Pydantic `schemas.py`.
- [x] **Phase 1 — WildReceipt Migration, EDA & Frozen Data Contract:** Migrated from synthetic FATURA2 (`archive/fatura2-v1`) to official OpenMMLab WildReceipt (`1,014` train / `253` val / `472` official test, `max_tokens = 229`, `25` values-only IOB2 labels in `configs/labels.json`), `download.py`, `bio_converter.py`, `reading_order.py`, `splitter.py`, `pytorch_dataset.py`, `scripts/prepare_data.py`, `reports/wildreceipt_eda_audit.json`, and visual overlays.
- [ ] **Phase 2 — Ingestion & OCR Pipeline:** Digital PDF parser + OpenCV preprocessor + PaddleOCR/EasyOCR wrapper returning `DocumentTokens` + reading-order stability tests.
- [ ] **Phase 3 — 6-Model NLP Benchmark (WildReceipt `official` split; 4 of 6 locked on `main`):**
  - [x] Implement shared `BaseSequenceTagger`, `evaluation/metrics.py`, `HMMTagger`, shared neural stack (`embeddings.py`, `crf.py`, `augmentation.py`, `trainer.py`), `BiRNNCRF`, `BiLSTMCRF`, `BiGRUCRF`, `scripts/train.py`, and `notebooks/02_kaggle_train_seq.ipynb`.
  - [x] Tune & commit **HMM** (`hmm`) on WildReceipt (`official/test`: `Micro-F1: 0.8154`, `SF-Macro-F1: 0.7452`, `Exact Doc Acc: 4.03%`, `48,764` params, `1.29 ms/doc`, `0.19 MB` `artifacts/checkpoints/hmm_best_model.pt`, `context_words=3` lookahead state splitting).
  - [x] Train & commit **BiRNN-CRF** (`birnn_crf`) on Kaggle GPU (`official/test`: `Micro-F1: 0.9067`, `SF-Macro-F1: 0.8694`, `Exact Doc Acc: 12.50%`, `1.02M` (`1,017,308`) params, `14.62 ms/doc`, `3.98 MB` `artifacts/checkpoints/birnn_crf_best_model.pt`).
  - [x] Train & commit **BiLSTM-CRF** (`bilstm_crf`) on Kaggle GPU (`official/test`: `Micro-F1: 0.9168`, `SF-Macro-F1: 0.8802`, `Exact Doc Acc: 15.25%`, `2.39M` (`2,385,884`) params, `13.88 ms/doc`, `9.20 MB` `artifacts/checkpoints/bilstm_crf_best_model.pt`, `val_sf_macro_f1 = 0.8889`).
  - [ ] Train & commit **BiGRU-CRF** (`bigru_crf`, Owner: Youssef) on Kaggle GPU (`reports/metrics/bigru_crf_official.json`).
  - [ ] Implement & train **BERT** (`bert`, Owner: Youssef) on Kaggle GPU via `notebooks/03_kaggle_train_tfm.ipynb` (`reports/metrics/bert_official.json`, host `> 50 MB` weights externally).
  - [x] Implement & train **LayoutLMv3** (`layoutlmv3`, Owner: Haddad) on Kaggle GPU (`official/test`: `Micro-F1: 0.9446`, `SF-Macro-F1: 0.8877`, `Exact Doc Acc: 25.85%`, `125.9M` (`125,936,793`) params, `93.93 ms/doc` on T4 GPU, `480.4 MB` weights stored externally / gitignored; `11/12` entities improved over BiLSTM-CRF, `TIPS` (`n=29`) lone outlier).
  - [ ] Rebuild unified `reports/benchmark_summary.{csv,json}` + run Colab OCR-degradation evaluation (`04_colab_ocr_eval.ipynb`).
- [ ] **Phase 4 — Normalization & Dual Storage:** Build `normalizer.py` (including geometric item/quantity/price pairing + math discrepancy flags), PostgreSQL ORM/repository, ChromaDB chunker/indexer, and `scripts/seed_local_db.py`.
- [ ] **Phase 5 — Conversational Analytics Engine:** Implement `llm_client.py`, 3-way `router.py`, `text_to_sql.py`, `rag.py`, `hybrid.py`, `charts.py`, and `summarizer.py`; verify on a 30-query QA suite.
- [ ] **Phase 6 — FastAPI Backend & Frontend UI:** Wire document upload, human-in-the-loop correction (`needs_review`), chat + interactive charts + SQL/citation drawer, and the 6-model benchmark dashboard.

---

## 7. Engineering Guardrails & Non-Negotiables

1. **Zero Data Leakage:** All 6 models must train/validate/test strictly on `data/processed/splits_wildreceipt.json` (`1,014 / 253 / 472`); never fit vocabularies, class weights, samplers, or HMM statistics on `val` or `test`.
2. **Strict Entity-Level Scoring:** Always report `seqeval` strict entity-level Precision, Recall, Micro-F1, Macro-F1, and support-filtered Macro-F1 (`mode="strict"`, `scheme=IOB2`) via `evaluation/metrics.py`; reconstruct word-level BIO tags from Transformer subwords before scoring.
3. **Read-Only SQL Safety:** The Text-to-SQL engine must ONLY connect via `analytics_readonly` and reject any non-`SELECT` statement before execution.
4. **No Arbitrary Code Execution for Charts:** Charts render deterministically on the frontend from validated JSON `ChartSpec` schemas—never `exec()` LLM-generated plotting code.
5. **Reproducibility & Artifact Hygiene:** Pin random seeds (`42`), log YAML configs with every run, commit `< 50 MB` checkpoints to `artifacts/checkpoints/<model_name>_best_model.pt` and metrics to `reports/metrics/<model_name>_official.json`, and keep `data/raw/`, `data/processed/*.parquet`, `.env`, and `> 50 MB` Transformer checkpoints out of regular Git.
