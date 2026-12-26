-- =============================================================================
-- DocuMind AI — PostgreSQL Initialization Script
-- Creates core relational schema and provisions the SELECT-only analytics role.
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- -----------------------------------------------------------------------------
-- 1. Core Tables
-- -----------------------------------------------------------------------------
-- No FK: rejected receipts do not yet have a documents row.
CREATE TABLE IF NOT EXISTS receipt_ingestion_log (
    event_id BIGSERIAL PRIMARY KEY,
    doc_id UUID NOT NULL,
    sample_id TEXT NOT NULL,
    batch_id TEXT NOT NULL,
    token_digest CHAR(64) NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('PENDING_FIX', 'RESOLVED')),
    detail TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_receipt_attempts ON receipt_ingestion_log (doc_id, event_id DESC);

CREATE TABLE IF NOT EXISTS documents (
    doc_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    sample_id VARCHAR(128) UNIQUE,
    filename VARCHAR(512) NOT NULL,
    doc_type VARCHAR(32) NOT NULL CHECK (doc_type IN ('invoice', 'receipt', 'report')),
    source VARCHAR(32) NOT NULL CHECK (source IN ('wildreceipt', 'upload')),
    split VARCHAR(32) CHECK (split IN ('train', 'val', 'test')),
    upload_timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    raw_text TEXT NOT NULL DEFAULT '',
    summary TEXT,
    extraction_model VARCHAR(64),
    source_model VARCHAR(64),
    avg_confidence DOUBLE PRECISION,
    needs_review BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(32) NOT NULL DEFAULT 'processed',
    verification_status VARCHAR(16) NOT NULL DEFAULT 'UNVERIFIED'
        CHECK (verification_status IN ('VERIFIED', 'UNVERIFIED')),
    ocr_recheck VARCHAR(16) NOT NULL DEFAULT 'NOT_REQUIRED'
        CHECK (ocr_recheck IN ('NOT_REQUIRED', 'UNAVAILABLE', 'FAILED', 'COMPLETED')),
    anomaly_flags JSONB NOT NULL DEFAULT '[]'::jsonb,
    corrections JSONB NOT NULL DEFAULT '[]'::jsonb,
    field_confidences JSONB NOT NULL DEFAULT '{}'::jsonb,
    original_spans JSONB NOT NULL DEFAULT '[]'::jsonb,
    candidates JSONB NOT NULL DEFAULT '[]'::jsonb
);

CREATE TABLE IF NOT EXISTS invoices (
    doc_id UUID PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
    invoice_number VARCHAR(128),
    seller_name VARCHAR(256),
    seller_address TEXT,
    seller_phone VARCHAR(64),
    seller_email VARCHAR(256),
    buyer_name VARCHAR(256),
    buyer_address TEXT,
    invoice_date DATE,
    due_date DATE,
    receipt_time VARCHAR(32),
    subtotal NUMERIC(12, 2),
    tax_amount NUMERIC(12, 2),
    tip_amount NUMERIC(12, 2),
    discount_amount NUMERIC(12, 2),
    total_amount NUMERIC(12, 2),
    estimated_total NUMERIC(12, 2),
    line_items_sum NUMERIC(12, 2),
    reconciliation_diff NUMERIC(12, 2),
    math_reconciled BOOLEAN,
    currency VARCHAR(10),
    payment_terms TEXT
);

CREATE TABLE IF NOT EXISTS line_items (
    item_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id UUID NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    description TEXT NOT NULL,
    quantity NUMERIC(12, 3),
    unit_price NUMERIC(12, 2),
    line_total NUMERIC(12, 2)
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title VARCHAR(256),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    message_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id UUID NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
    role VARCHAR(16) NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    routed_intent VARCHAR(16) CHECK (routed_intent IN ('analytical', 'semantic', 'hybrid')),
    generated_sql TEXT,
    retrieved_doc_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    chart_spec JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexes for analytical queries and filtering
CREATE INDEX IF NOT EXISTS idx_documents_sample_id ON documents(sample_id);
CREATE INDEX IF NOT EXISTS idx_documents_doc_type ON documents(doc_type);
CREATE INDEX IF NOT EXISTS idx_documents_split ON documents(split);
CREATE INDEX IF NOT EXISTS idx_documents_needs_review ON documents(needs_review);
CREATE INDEX IF NOT EXISTS idx_documents_verification_status ON documents(verification_status);
CREATE INDEX IF NOT EXISTS idx_invoices_invoice_date ON invoices(invoice_date);
CREATE INDEX IF NOT EXISTS idx_invoices_seller_name ON invoices(seller_name);
CREATE INDEX IF NOT EXISTS idx_invoices_currency ON invoices(currency);
CREATE INDEX IF NOT EXISTS idx_invoices_math_reconciled ON invoices(math_reconciled);
CREATE INDEX IF NOT EXISTS idx_invoices_total_amount ON invoices(total_amount);
CREATE INDEX IF NOT EXISTS idx_line_items_doc_id ON line_items(doc_id);
CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id ON chat_messages(session_id);

-- -----------------------------------------------------------------------------
-- 2. Dedicated Read-Only Role for Text-to-SQL Guardrails
-- -----------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'analytics_readonly') THEN
        CREATE ROLE analytics_readonly WITH LOGIN PASSWORD 'change_me_readonly_password';
    END IF;
END
$$;

REVOKE ALL ON SCHEMA public FROM analytics_readonly;
GRANT USAGE ON SCHEMA public TO analytics_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO analytics_readonly;
REVOKE SELECT ON receipt_ingestion_log FROM analytics_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO analytics_readonly;

-- Enforce safe execution limits for LLM-generated analytical queries
ALTER ROLE analytics_readonly SET statement_timeout = '5000ms';
ALTER ROLE analytics_readonly SET default_transaction_read_only = on;
