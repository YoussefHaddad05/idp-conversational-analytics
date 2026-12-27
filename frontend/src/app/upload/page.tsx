"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FileUp,
  Loader2,
  Trash2,
} from "lucide-react";
import { AnomalyBadge } from "@/components/AnomalyBadge";
import { formatNumericValue } from "@/components/ChartRenderer";
import { StatusBadge } from "@/components/StatusBadge";
import { APIError, deleteDocument, getHealth, uploadDocument } from "@/lib/api";
import type { DocumentDetailResponse, DocumentType } from "@/lib/types";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const MODEL_HINTS: Record<string, string> = {
  bilstm_crf: "Fast CPU inference (~14 ms/doc, 0.9168 Micro-F1)",
  bigru_crf: "Fast CPU inference (~14 ms/doc, 0.9176 Micro-F1)",
  birnn_crf: "Fast baseline recurrent CRF (0.9067 Micro-F1)",
  hmm: "Ultra-fast statistical HMM (~1.3 ms/doc, 0.8154 Micro-F1)",
  layoutlmv3: "Multimodal Transformer + 2D image features (0.9484 Micro-F1)",
};

export default function UploadPage() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [models, setModels] = useState<string[]>([
    "bilstm_crf",
    "bigru_crf",
    "birnn_crf",
    "hmm",
    "layoutlmv3",
  ]);
  const [modelName, setModelName] = useState("bilstm_crf");
  const [docType, setDocType] = useState<DocumentType>("receipt");
  const [ocrAvailable, setOcrAvailable] = useState<boolean | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DocumentDetailResponse | null>(null);
  const [deletedNotice, setDeletedNotice] = useState(false);

  useEffect(() => {
    let active = true;
    const loadHealth = async () => {
      try {
        const h = await getHealth();
        if (!active) return;
        setOcrAvailable(Boolean(h.ocr.available));
        if (h.available_ner_models.length > 0) {
          setModels(h.available_ner_models);
          if (!h.available_ner_models.includes("bilstm_crf")) {
            setModelName(h.available_ner_models[0]);
          }
        }
      } catch {
        // Keep defaults cleanly if backend health probe fails
      }
    };
    void loadHealth();
    return () => {
      active = false;
    };
  }, []);

  const selectFile = (candidate: File | null) => {
    setError(null);
    setDeletedNotice(false);
    if (!candidate) {
      setFile(null);
      return;
    }
    if (candidate.size === 0) {
      setError("Selected file is empty (0 bytes).");
      setFile(null);
      return;
    }
    if (candidate.size > MAX_UPLOAD_BYTES) {
      setError("Selected file exceeds the 10 MB upload limit.");
      setFile(null);
      return;
    }
    setFile(candidate);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) {
      setError("Please select a .pdf, .png, .jpg, or .jpeg file first.");
      return;
    }
    setSubmitting(true);
    setError(null);
    setDeletedNotice(false);
    try {
      const resp = await uploadDocument(file, modelName, docType);
      setResult(resp.document);
    } catch (err) {
      if (err instanceof APIError) {
        setError(`Error ${err.status || "Network"}: ${err.detail}`);
      } else {
        setError(err instanceof Error ? err.message : "Upload failed.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleDeleteTestUpload = async () => {
    if (!result) return;
    setDeleting(true);
    setError(null);
    try {
      await deleteDocument(result.doc_id);
      setResult(null);
      setFile(null);
      setDeletedNotice(true);
      if (inputRef.current) inputRef.current.value = "";
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete uploaded document.");
    } finally {
      setDeleting(false);
    }
  };

  const resetUpload = () => {
    setResult(null);
    setFile(null);
    setError(null);
    setDeletedNotice(false);
    if (inputRef.current) inputRef.current.value = "";
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Document Upload &amp; Extraction
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Upload a receipt image or PDF to run OCR/PyMuPDF extraction, NER sequence labeling,
          arithmetic reconciliation, PostgreSQL storage, and ChromaDB indexing.
        </p>
      </div>

      {ocrAvailable === false ? (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          Local OCR engine reports unavailable (
          <code className="rounded bg-amber-100 px-1 py-0.5 font-mono text-xs">
            ocr.available = false
          </code>
          ). Digital PDFs will still ingest via PyMuPDF, while scanned images may return HTTP 503.
        </div>
      ) : null}

      {deletedNotice ? (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-sm text-emerald-800">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>Test upload deleted cleanly from PostgreSQL, ChromaDB, and local uploads.</span>
        </div>
      ) : null}

      {error ? (
        <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      ) : null}

      <form
        onSubmit={handleSubmit}
        className="space-y-5 rounded-xl border border-slate-200 bg-white p-6 shadow-sm"
      >
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            const dropped = e.dataTransfer.files?.[0] ?? null;
            selectFile(dropped);
          }}
          onClick={() => inputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition ${
            dragActive
              ? "border-teal-600 bg-teal-50/50"
              : "border-slate-300 bg-slate-50 hover:border-teal-500 hover:bg-slate-100/70"
          }`}
        >
          <FileUp className="h-9 w-9 text-teal-700" />
          <div className="mt-3 text-sm font-semibold text-slate-900">
            {file ? file.name : "Drop a receipt image or PDF here, or click to browse"}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {file
              ? `${(file.size / 1024).toFixed(1)} KB selected`
              : "Accepted: .pdf, .png, .jpg, .jpeg (max 10 MB)"}
          </div>
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,.png,.jpg,.jpeg"
            className="hidden"
            onChange={(e) => selectFile(e.target.files?.[0] ?? null)}
          />
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-slate-600">
              NER Extraction Model
            </label>
            <select
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-teal-600 focus:outline-none"
            >
              {models.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
            <p className="mt-1 text-xs text-slate-500">
              {MODEL_HINTS[modelName] ?? "Locked WildReceipt sequence labeling model"}
            </p>
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-slate-600">
              Document Type
            </label>
            <select
              value={docType}
              onChange={(e) => setDocType(e.target.value as DocumentType)}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-teal-600 focus:outline-none"
            >
              <option value="receipt">receipt</option>
              <option value="invoice">invoice</option>
              <option value="report">report</option>
            </select>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="submit"
            disabled={submitting || !file}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-700 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-teal-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileUp className="h-4 w-4" />}
            {submitting ? "Extracting & Indexing..." : "Upload & Extract"}
          </button>
          {file ? (
            <button
              type="button"
              onClick={resetUpload}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              Clear
            </button>
          ) : null}
        </div>
      </form>

      {result ? (
        <div className="space-y-5 rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-lg font-bold text-slate-900">
                  {result.seller_name || "Unknown Merchant"}
                </h2>
                <StatusBadge kind="reconciled" value={result.math_reconciled} />
                <StatusBadge kind="verification" value={result.status} />
              </div>
              <p className="mt-1 text-xs text-slate-500">
                doc_id: {result.doc_id} · model: {result.extraction_model}
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <Link
                href={`/documents/${result.doc_id}`}
                className="rounded-lg bg-teal-700 px-3.5 py-2 text-sm font-medium text-white hover:bg-teal-800"
              >
                Open Full HITL Review
              </Link>
              <button
                type="button"
                onClick={resetUpload}
                className="rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
              >
                Upload Another
              </button>
              <button
                type="button"
                disabled={deleting}
                onClick={handleDeleteTestUpload}
                className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2 text-sm font-medium text-rose-700 hover:bg-rose-100 disabled:opacity-50"
              >
                <Trash2 className="h-4 w-4" />
                {deleting ? "Deleting..." : "Delete Test Upload"}
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4 text-sm sm:grid-cols-5">
            <FieldBox label="Date" value={result.invoice_date ?? "—"} />
            <FieldBox label="Currency" value={result.currency ?? "Unspecified"} />
            <FieldBox label="Subtotal" value={formatNumericValue(result.subtotal)} />
            <FieldBox label="Tax" value={formatNumericValue(result.tax_amount)} />
            <FieldBox
              label="Total"
              value={`${result.currency ? `${result.currency} ` : ""}${formatNumericValue(
                result.total_amount,
              )}`}
            />
          </div>

          {result.anomaly_flags.length > 0 ? (
            <div>
              <div className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Anomaly Flags
              </div>
              <div className="flex flex-wrap gap-1.5">
                {result.anomaly_flags.map((flag) => (
                  <AnomalyBadge key={flag} flag={flag} />
                ))}
              </div>
            </div>
          ) : null}

          <div>
            <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
              Extracted Line Items ({result.line_items.length})
            </div>
            {result.line_items.length === 0 ? (
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-500">
                No line items extracted.
              </div>
            ) : (
              <div className="overflow-x-auto rounded-lg border border-slate-200">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Description</th>
                      <th className="px-3 py-2 font-semibold">Qty</th>
                      <th className="px-3 py-2 font-semibold">Unit Price</th>
                      <th className="px-3 py-2 font-semibold">Line Total</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {result.line_items.map((item) => (
                      <tr key={item.item_id}>
                        <td className="px-3 py-2 font-medium text-slate-800">{item.description}</td>
                        <td className="px-3 py-2 text-slate-600">{formatNumericValue(item.quantity)}</td>
                        <td className="px-3 py-2 text-slate-600">
                          {formatNumericValue(item.unit_price)}
                        </td>
                        <td className="px-3 py-2 text-slate-800">
                          {formatNumericValue(item.line_total)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      ) : null}
    </div>
  );
}

function FieldBox({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
      <div className="text-xs font-medium text-slate-500">{label}</div>
      <div className="mt-1 font-semibold text-slate-900">{value}</div>
    </div>
  );
}
