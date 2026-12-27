"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  ExternalLink,
  Plus,
  Save,
  Trash2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { AnomalyBadge } from "@/components/AnomalyBadge";
import { formatNumericValue } from "@/components/ChartRenderer";
import { StatusBadge } from "@/components/StatusBadge";
import {
  deleteDocument,
  getDocumentDetail,
  getDocumentImageUrl,
  reviewDocument,
} from "@/lib/api";
import type { DocumentDetailResponse, VerificationStatus } from "@/lib/types";

interface EditableLineItem {
  description: string;
  quantity: string;
  unit_price: string;
  line_total: string;
}

function toNumOrNull(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const val = Number(trimmed);
  return Number.isNaN(val) ? null : val;
}

export default function DocumentReviewPage() {
  const params = useParams<{ docId: string }>();
  const router = useRouter();
  const docId = String(params.docId ?? "");

  const [doc, setDoc] = useState<DocumentDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [zoomed, setZoomed] = useState(false);
  const [showRaw, setShowRaw] = useState(false);

  const [sellerName, setSellerName] = useState("");
  const [sellerAddress, setSellerAddress] = useState("");
  const [invoiceDate, setInvoiceDate] = useState("");
  const [currency, setCurrency] = useState("");
  const [subtotal, setSubtotal] = useState("");
  const [taxAmount, setTaxAmount] = useState("");
  const [tipAmount, setTipAmount] = useState("");
  const [totalAmount, setTotalAmount] = useState("");
  const [verificationStatus, setVerificationStatus] =
    useState<VerificationStatus>("VERIFIED");
  const [needsReview, setNeedsReview] = useState(false);
  const [correctionNote, setCorrectionNote] = useState("");
  const [lineItems, setLineItems] = useState<EditableLineItem[]>([]);

  const populateForm = (d: DocumentDetailResponse) => {
    setSellerName(d.seller_name ?? "");
    setSellerAddress(d.seller_address ?? "");
    setInvoiceDate(d.invoice_date ?? "");
    setCurrency(d.currency ?? "");
    setSubtotal(d.subtotal !== null ? String(d.subtotal) : "");
    setTaxAmount(d.tax_amount !== null ? String(d.tax_amount) : "");
    setTipAmount(d.tip_amount !== null ? String(d.tip_amount) : "");
    setTotalAmount(d.total_amount !== null ? String(d.total_amount) : "");
    setVerificationStatus(
      d.verification_status === "VERIFIED" ? "VERIFIED" : "UNVERIFIED",
    );
    setNeedsReview(Boolean(d.needs_review));
    setLineItems(
      d.line_items.map((it) => ({
        description: it.description,
        quantity: it.quantity !== null ? String(it.quantity) : "",
        unit_price: it.unit_price !== null ? String(it.unit_price) : "",
        line_total: it.line_total !== null ? String(it.line_total) : "",
      })),
    );
  };

  useEffect(() => {
    let active = true;
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const detail = await getDocumentDetail(docId);
        if (!active) return;
        setDoc(detail);
        populateForm(detail);
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load document.");
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    if (docId) void load();
    return () => {
      active = false;
    };
  }, [docId]);

  const subVal = toNumOrNull(subtotal);
  const taxVal = toNumOrNull(taxAmount) ?? 0;
  const tipVal = toNumOrNull(tipAmount) ?? 0;
  const totVal = toNumOrNull(totalAmount);
  const previewDiff =
    subVal !== null && totVal !== null
      ? Number((totVal - subVal - taxVal - tipVal).toFixed(2))
      : null;

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    setToast(null);
    try {
      const updated = await reviewDocument(docId, {
        seller_name: sellerName.trim() || null,
        seller_address: sellerAddress.trim() || null,
        invoice_date: invoiceDate.trim() || null,
        currency: currency.trim() ? currency.trim().toUpperCase() : null,
        subtotal: subtotal.trim() || null,
        tax_amount: taxAmount.trim() || null,
        tip_amount: tipAmount.trim() || null,
        total_amount: totalAmount.trim() || null,
        verification_status: verificationStatus,
        needs_review: needsReview,
        correction_note: correctionNote.trim() || null,
        line_items: lineItems
          .filter((it) => it.description.trim().length > 0)
          .map((it) => ({
            description: it.description.trim(),
            quantity: it.quantity.trim() || null,
            unit_price: it.unit_price.trim() || null,
            line_total: it.line_total.trim() || null,
          })),
      });
      setDoc(updated);
      populateForm(updated);
      setCorrectionNote("");
      setToast("Saved to PostgreSQL and synced to ChromaDB.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save review correction.");
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    if (!window.confirm("Delete this document permanently from PostgreSQL and ChromaDB?")) {
      return;
    }
    setDeleting(true);
    setError(null);
    try {
      await deleteDocument(docId);
      router.push("/documents");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed.");
      setDeleting(false);
    }
  };

  if (loading) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
        Loading receipt detail...
      </div>
    );
  }

  if (!doc) {
    return (
      <div className="space-y-4">
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error ?? "Document not found."}
        </div>
        <Link href="/documents" className="text-sm font-medium text-teal-700 hover:underline">
          ← Back to Review Queue
        </Link>
      </div>
    );
  }

  const imageUrl = getDocumentImageUrl(doc.doc_id);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Link
            href="/documents"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            <ArrowLeft className="h-4 w-4" />
            Queue
          </Link>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-xl font-bold text-slate-900">
                {doc.seller_name || "HITL Receipt Review"}
              </h1>
              <StatusBadge kind="reconciled" value={doc.math_reconciled} />
              <StatusBadge kind="verification" value={doc.status} />
            </div>
            <p className="text-xs text-slate-500">
              {doc.sample_id ?? doc.doc_id} · source={doc.source} · split={doc.split ?? "—"} ·
              model={doc.extraction_model ?? "—"}
            </p>
          </div>
        </div>

        <button
          type="button"
          disabled={deleting}
          onClick={handleDelete}
          className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-sm font-medium text-rose-700 hover:bg-rose-100 disabled:opacity-50"
        >
          <Trash2 className="h-4 w-4" />
          {deleting ? "Deleting..." : "Delete Document"}
        </button>
      </div>

      {toast ? (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{toast}</span>
        </div>
      ) : null}

      {error ? (
        <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="mb-3 flex items-center justify-between">
              <span className="text-sm font-semibold text-slate-900">Receipt Preview</span>
              {doc.has_image ? (
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setZoomed((z) => !z)}
                    className="inline-flex items-center gap-1 rounded border border-slate-300 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    {zoomed ? <ZoomOut className="h-3.5 w-3.5" /> : <ZoomIn className="h-3.5 w-3.5" />}
                    {zoomed ? "Fit" : "Zoom"}
                  </button>
                  <a
                    href={imageUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded border border-slate-300 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    Open
                  </a>
                </div>
              ) : null}
            </div>

            {doc.has_image ? (
              <div className="max-h-[540px] overflow-auto rounded-lg border border-slate-200 bg-slate-100 p-2">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={imageUrl}
                  alt={doc.filename}
                  className={zoomed ? "max-w-none w-[150%] rounded" : "mx-auto max-h-[500px] w-auto rounded"}
                />
              </div>
            ) : (
              <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-8 text-center text-xs text-slate-500">
                No local raster image stored for `{doc.filename}` (digital document).
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <button
              type="button"
              onClick={() => setShowRaw((s) => !s)}
              className="flex w-full items-center justify-between text-left text-sm font-semibold text-slate-900"
            >
              <span>Raw Extracted Text</span>
              <span className="text-xs font-normal text-teal-700">
                {showRaw ? "Hide" : "Show"}
              </span>
            </button>
            {showRaw ? (
              <pre className="mt-3 max-h-60 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-50 p-3 font-mono text-xs text-slate-700">
                {doc.raw_text || "(empty)"}
              </pre>
            ) : null}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
              Anomaly Flags &amp; Audit Notes
            </div>
            <div className="flex flex-wrap gap-1.5">
              {doc.anomaly_flags.length === 0 ? (
                <span className="text-xs text-slate-400">No anomaly flags</span>
              ) : (
                doc.anomaly_flags.map((flag) => <AnomalyBadge key={flag} flag={flag} />)
              )}
            </div>
            {doc.corrections.length > 0 ? (
              <ul className="mt-3 list-disc space-y-1 pl-4 text-xs text-slate-600">
                {doc.corrections.map((c, idx) => (
                  <li key={idx}>{c}</li>
                ))}
              </ul>
            ) : null}
          </div>
        </div>

        <form
          onSubmit={handleSave}
          className="space-y-5 rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-7"
        >
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-semibold text-slate-600">Merchant Name</label>
              <input
                type="text"
                value={sellerName}
                onChange={(e) => setSellerName(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600">
                Invoice Date (YYYY-MM-DD)
              </label>
              <input
                type="date"
                value={invoiceDate}
                onChange={(e) => setInvoiceDate(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <div className="sm:col-span-2">
              <label className="block text-xs font-semibold text-slate-600">Merchant Address</label>
              <input
                type="text"
                value={sellerAddress}
                onChange={(e) => setSellerAddress(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600">Currency (ISO)</label>
              <input
                type="text"
                maxLength={10}
                value={currency}
                onChange={(e) => setCurrency(e.target.value)}
                placeholder="USD / GBP / EUR / MYR"
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm uppercase"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600">Subtotal</label>
              <input
                type="text"
                value={subtotal}
                onChange={(e) => setSubtotal(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600">Tax Amount</label>
              <input
                type="text"
                value={taxAmount}
                onChange={(e) => setTaxAmount(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600">Tip Amount</label>
              <input
                type="text"
                value={tipAmount}
                onChange={(e) => setTipAmount(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600">Total Amount</label>
              <input
                type="text"
                value={totalAmount}
                onChange={(e) => setTotalAmount(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm font-semibold"
              />
            </div>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700">
            <span className="font-semibold">Live Math Preview:</span>{" "}
            {previewDiff === null
              ? "Enter Subtotal & Total to preview arithmetic diff."
              : Math.abs(previewDiff) <= 0.01
                ? "Balanced (total - subtotal - tax - tip = 0.00)"
                : `Difference = ${formatNumericValue(previewDiff)} (total - subtotal - tax - tip)`}
          </div>

          <div>
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                Line Items ({lineItems.length})
              </span>
              <button
                type="button"
                onClick={() =>
                  setLineItems((prev) => [
                    ...prev,
                    { description: "", quantity: "1", unit_price: "", line_total: "" },
                  ])
                }
                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Plus className="h-3.5 w-3.5" /> Add Row
              </button>
            </div>
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-2.5 py-2 text-left">Description</th>
                    <th className="px-2.5 py-2 text-left w-20">Qty</th>
                    <th className="px-2.5 py-2 text-left w-24">Unit</th>
                    <th className="px-2.5 py-2 text-left w-24">Total</th>
                    <th className="px-2 py-2 w-10" />
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {lineItems.map((item, idx) => (
                    <tr key={idx}>
                      <td className="p-1.5">
                        <input
                          type="text"
                          value={item.description}
                          onChange={(e) =>
                            setLineItems((prev) =>
                              prev.map((row, i) =>
                                i === idx ? { ...row, description: e.target.value } : row,
                              ),
                            )
                          }
                          className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
                        />
                      </td>
                      <td className="p-1.5">
                        <input
                          type="text"
                          value={item.quantity}
                          onChange={(e) =>
                            setLineItems((prev) =>
                              prev.map((row, i) =>
                                i === idx ? { ...row, quantity: e.target.value } : row,
                              ),
                            )
                          }
                          className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
                        />
                      </td>
                      <td className="p-1.5">
                        <input
                          type="text"
                          value={item.unit_price}
                          onChange={(e) =>
                            setLineItems((prev) =>
                              prev.map((row, i) =>
                                i === idx ? { ...row, unit_price: e.target.value } : row,
                              ),
                            )
                          }
                          className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
                        />
                      </td>
                      <td className="p-1.5">
                        <input
                          type="text"
                          value={item.line_total}
                          onChange={(e) =>
                            setLineItems((prev) =>
                              prev.map((row, i) =>
                                i === idx ? { ...row, line_total: e.target.value } : row,
                              ),
                            )
                          }
                          className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
                        />
                      </td>
                      <td className="p-1.5 text-center">
                        <button
                          type="button"
                          onClick={() =>
                            setLineItems((prev) => prev.filter((_, i) => i !== idx))
                          }
                          className="text-slate-400 hover:text-rose-600"
                          title="Remove row"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 border-t border-slate-200 pt-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-semibold text-slate-600">
                Verification Status
              </label>
              <select
                value={verificationStatus}
                onChange={(e) =>
                  setVerificationStatus(e.target.value as VerificationStatus)
                }
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              >
                <option value="VERIFIED">VERIFIED</option>
                <option value="UNVERIFIED">UNVERIFIED</option>
              </select>
            </div>
            <div className="flex items-end pb-2">
              <label className="inline-flex items-center gap-2 text-sm text-slate-700">
                <input
                  type="checkbox"
                  checked={needsReview}
                  onChange={(e) => setNeedsReview(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-300 text-teal-700"
                />
                Flag for further review (`needs_review`)
              </label>
            </div>
            <div className="sm:col-span-2">
              <label className="block text-xs font-semibold text-slate-600">
                Correction Note (optional)
              </label>
              <input
                type="text"
                value={correctionNote}
                onChange={(e) => setCorrectionNote(e.target.value)}
                placeholder="Reason for manual edit..."
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              />
            </div>
          </div>

          <div className="flex justify-end">
            <button
              type="submit"
              disabled={saving}
              className="inline-flex items-center gap-2 rounded-lg bg-teal-700 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-teal-800 disabled:opacity-50"
            >
              <Save className="h-4 w-4" />
              {saving ? "Saving & Syncing..." : "Save & Verify"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
