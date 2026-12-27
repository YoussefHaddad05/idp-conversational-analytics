"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, RotateCcw, Search } from "lucide-react";
import { AnomalyBadge } from "@/components/AnomalyBadge";
import { formatNumericValue } from "@/components/ChartRenderer";
import { StatusBadge } from "@/components/StatusBadge";
import { getAnalyticsSummary, listDocuments } from "@/lib/api";
import type { DocumentListResponse } from "@/lib/types";

const PAGE_SIZE = 25;

function DocumentsExplorerInner() {
  const router = useRouter();
  const searchParams = useSearchParams();

  const [search, setSearch] = useState(() => searchParams.get("search") ?? "");
  const [needsReview, setNeedsReview] = useState<string>(() => {
    const val = searchParams.get("needs_review");
    if (val === "true") return "true";
    if (val === "false") return "false";
    return "all";
  });
  const [anomalyFlag, setAnomalyFlag] = useState(() => searchParams.get("anomaly_flag") ?? "");
  const [currency, setCurrency] = useState(() => searchParams.get("currency") ?? "");
  const [split, setSplit] = useState(() => searchParams.get("split") ?? "");
  const [offset, setOffset] = useState(0);

  const searchParamStr = searchParams.toString();
  useEffect(() => {
    const params = new URLSearchParams(searchParamStr);
    setSearch(params.get("search") ?? "");
    const nr = params.get("needs_review");
    setNeedsReview(nr === "true" ? "true" : nr === "false" ? "false" : "all");
    setAnomalyFlag(params.get("anomaly_flag") ?? "");
    setCurrency(params.get("currency") ?? "");
    setSplit(params.get("split") ?? "");
    setOffset(0);
  }, [searchParamStr]);

  const [knownFlags, setKnownFlags] = useState<string[]>([
    "INCOMPLETE_LINE_ITEMS",
    "UNPAIRED_LINE_FIELD",
    "MISSING_DATE",
    "MISSING_TOTAL",
    "MATH_MISMATCH",
    "SUBTOTAL_GT_TOTAL",
    "LINE_SUM_MISMATCH",
    "INVALID_AMOUNT",
    "INVALID_QUANTITY",
  ]);
  const [knownCurrencies, setKnownCurrencies] = useState<string[]>([
    "USD",
    "GBP",
    "EUR",
    "MYR",
    "CHF",
    "AED",
    "SGD",
    "THB",
    "VND",
    "XCD",
    "CAD",
  ]);

  const [data, setData] = useState<DocumentListResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const loadOptions = async () => {
      try {
        const sum = await getAnalyticsSummary();
        if (!active) return;
        const flags = Object.keys(sum.anomaly_breakdown);
        const currs = Object.keys(sum.currencies);
        if (flags.length > 0) setKnownFlags(flags);
        if (currs.length > 0) setKnownCurrencies(currs);
      } catch {
        // Keep static fallbacks if summary fails
      }
    };
    void loadOptions();
    return () => {
      active = false;
    };
  }, []);

  const fetchDocs = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await listDocuments({
        search: search.trim() || undefined,
        needs_review:
          needsReview === "true" ? true : needsReview === "false" ? false : undefined,
        anomaly_flag: anomalyFlag || undefined,
        currency: currency || undefined,
        split: split || undefined,
        limit: PAGE_SIZE,
        offset,
      });
      setData(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load documents.");
    } finally {
      setLoading(false);
    }
  }, [search, needsReview, anomalyFlag, currency, split, offset]);

  useEffect(() => {
    void fetchDocs();
  }, [fetchDocs]);

  const resetFilters = () => {
    setSearch("");
    setNeedsReview("all");
    setAnomalyFlag("");
    setCurrency("");
    setSplit("");
    setOffset(0);
    router.replace("/documents");
  };

  const total = data?.total ?? 0;
  const items = data?.items ?? [];
  const startRow = total === 0 ? 0 : offset + 1;
  const endRow = Math.min(offset + PAGE_SIZE, total);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Receipts Explorer &amp; Review Queue
        </h1>
        <p className="mt-1 text-sm text-slate-600">
          Filter seeded and uploaded receipts by merchant, anomaly flag, currency, or review state.
        </p>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-6">
          <div className="relative md:col-span-2">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setOffset(0);
              }}
              placeholder="Search merchant, sample ID, or OCR text..."
              className="w-full rounded-lg border border-slate-300 bg-white py-2 pl-9 pr-3 text-sm text-slate-900 focus:border-teal-600 focus:outline-none"
            />
          </div>

          <select
            value={needsReview}
            onChange={(e) => {
              setNeedsReview(e.target.value);
              setOffset(0);
            }}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-teal-600 focus:outline-none"
          >
            <option value="all">Review: All</option>
            <option value="true">Needs Review</option>
            <option value="false">Verified / Clear</option>
          </select>

          <select
            value={anomalyFlag}
            onChange={(e) => {
              setAnomalyFlag(e.target.value);
              setOffset(0);
            }}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-teal-600 focus:outline-none"
          >
            <option value="">Anomaly: All</option>
            {knownFlags.map((flag) => (
              <option key={flag} value={flag}>
                {flag}
              </option>
            ))}
          </select>

          <select
            value={currency}
            onChange={(e) => {
              setCurrency(e.target.value);
              setOffset(0);
            }}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-teal-600 focus:outline-none"
          >
            <option value="">Currency: All</option>
            {knownCurrencies.map((curr) => (
              <option key={curr} value={curr}>
                {curr}
              </option>
            ))}
          </select>

          <div className="flex gap-2">
            <select
              value={split}
              onChange={(e) => {
                setSplit(e.target.value);
                setOffset(0);
              }}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-teal-600 focus:outline-none"
            >
              <option value="">Split: All</option>
              <option value="train">train</option>
              <option value="val">val</option>
              <option value="test">test</option>
              <option value="upload">upload</option>
            </select>

            <button
              type="button"
              onClick={resetFilters}
              title="Reset Filters"
              className="inline-flex shrink-0 items-center justify-center rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-700 hover:bg-slate-50"
            >
              <RotateCcw className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>

      {error ? (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      ) : null}

      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
            <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-600">
              <tr>
                <th className="px-4 py-3">Merchant / Sample</th>
                <th className="px-4 py-3">Date</th>
                <th className="px-4 py-3">Total</th>
                <th className="px-4 py-3">Reconciliation</th>
                <th className="px-4 py-3">Anomaly Flags</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {loading ? (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center text-sm text-slate-500">
                    Loading documents...
                  </td>
                </tr>
              ) : items.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center text-sm text-slate-500">
                    No receipts match the current filters.
                  </td>
                </tr>
              ) : (
                items.map((doc) => (
                  <tr key={doc.doc_id} className="hover:bg-slate-50/80">
                    <td className="px-4 py-3">
                      <div className="font-semibold text-slate-900">
                        {doc.seller_name || "Unknown Merchant"}
                      </div>
                      <div className="text-xs text-slate-500">
                        {doc.sample_id ?? doc.doc_id.slice(0, 8)} · {doc.split ?? doc.source}
                      </div>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-slate-700">
                      {doc.invoice_date ?? "—"}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 font-medium text-slate-900">
                      {doc.currency ? `${doc.currency} ` : ""}
                      {formatNumericValue(doc.total_amount)}
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge kind="reconciled" value={doc.math_reconciled} />
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex max-w-xs flex-wrap gap-1">
                        {doc.anomaly_flags.length === 0 ? (
                          <span className="text-xs text-slate-400">None</span>
                        ) : (
                          <>
                            {doc.anomaly_flags.slice(0, 3).map((flag) => (
                              <AnomalyBadge key={flag} flag={flag} />
                            ))}
                            {doc.anomaly_flags.length > 3 ? (
                              <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-600">
                                +{doc.anomaly_flags.length - 3}
                              </span>
                            ) : null}
                          </>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge kind="verification" value={doc.status} />
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 text-right">
                      <Link
                        href={`/documents/${doc.doc_id}`}
                        className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:border-teal-600 hover:text-teal-800"
                      >
                        Review
                      </Link>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-600">
          <div>
            Showing {startRow}–{endRow} of {total.toLocaleString()} receipts
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={offset === 0 || loading}
              onClick={() => setOffset((prev) => Math.max(0, prev - PAGE_SIZE))}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" /> Prev
            </button>
            <button
              type="button"
              disabled={offset + PAGE_SIZE >= total || loading}
              onClick={() => setOffset((prev) => prev + PAGE_SIZE)}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-40"
            >
              Next <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function DocumentsPage() {
  return (
    <Suspense
      fallback={
        <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
          Loading Review Queue...
        </div>
      }
    >
      <DocumentsExplorerInner />
    </Suspense>
  );
}
