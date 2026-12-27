"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  ArrowRight,
  CalendarCheck,
  CheckCircle2,
  ClipboardCheck,
  Database,
  FileText,
  ListChecks,
  MessageSquareText,
  UploadCloud,
} from "lucide-react";
import { getAnalyticsSummary, getHealth } from "@/lib/api";
import type { AnalyticsSummaryResponse, HealthResponse } from "@/lib/types";
import { formatNumericValue } from "@/components/ChartRenderer";

export default function OverviewPage() {
  const router = useRouter();
  const [summary, setSummary] = useState<AnalyticsSummaryResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const [sumRes, healthRes] = await Promise.all([getAnalyticsSummary(), getHealth()]);
        if (active) {
          setSummary(sumRes);
          setHealth(healthRes);
          setError(null);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load dashboard summary.");
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, []);

  const totalDocs = summary?.db_summary.documents ?? 0;
  const missingDates = summary?.anomaly_breakdown.MISSING_DATE ?? 0;
  const datedDocs = Math.max(0, totalDocs - missingDates);
  const reconciled = summary?.reconciliation.reconciled ?? 0;
  const needsReview = summary?.reconciliation.needs_review ?? 0;
  const lineItems = summary?.db_summary.line_items ?? 0;

  const storeData = (summary?.top_stores ?? []).slice(0, 8);
  const currencyData = Object.entries(summary?.currencies ?? {}).map(([currency, count]) => ({
    currency,
    count,
  }));
  const anomalyEntries = Object.entries(summary?.anomaly_breakdown ?? {}).slice(0, 10);
  const anomalyData = anomalyEntries.map(([flag, count]) => ({ flag, count }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            DocuMind AI Overview
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            PostgreSQL receipt warehouse, ChromaDB vector index, and multi-model NER extraction health.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Link
            href="/upload"
            className="inline-flex items-center gap-2 rounded-lg bg-teal-700 px-3.5 py-2 text-sm font-medium text-white shadow-sm hover:bg-teal-800"
          >
            <UploadCloud className="h-4 w-4" />
            Upload Receipt
          </Link>
          <Link
            href="/documents?needs_review=true"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            <ClipboardCheck className="h-4 w-4" />
            Review Queue
          </Link>
          <Link
            href="/chat"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            <MessageSquareText className="h-4 w-4" />
            Analytics Chat
          </Link>
        </div>
      </div>

      {error ? (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-5">
        <KpiCard
          label="Total Receipts"
          value={loading ? "..." : formatNumericValue(totalDocs)}
          sub={summary?.db_summary.splits ? `train/val/test/seeded` : undefined}
          icon={FileText}
        />
        <KpiCard
          label="Dated Receipts"
          value={loading ? "..." : formatNumericValue(datedDocs)}
          sub={totalDocs ? `${Math.round((datedDocs / totalDocs) * 100)}% coverage` : undefined}
          icon={CalendarCheck}
        />
        <KpiCard
          label="Math Reconciled"
          value={loading ? "..." : formatNumericValue(reconciled)}
          sub={`${formatNumericValue(summary?.reconciliation.mismatched ?? 0)} mismatched`}
          icon={CheckCircle2}
        />
        <KpiCard
          label="Needs Review"
          value={loading ? "..." : formatNumericValue(needsReview)}
          sub={`${formatNumericValue(summary?.reconciliation.verified ?? 0)} verified`}
          icon={ClipboardCheck}
        />
        <KpiCard
          label="Total Line Items"
          value={loading ? "..." : formatNumericValue(lineItems)}
          sub={
            totalDocs > 0
              ? `${(lineItems / totalDocs).toFixed(2)} avg per receipt`
              : undefined
          }
          icon={ListChecks}
        />
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-900">
          <Database className="h-4 w-4 text-teal-700" />
          Live Infrastructure Health
        </div>
        {health ? (
          <div className="grid grid-cols-1 gap-3 text-sm sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
              <div className="text-xs font-medium text-slate-500">PostgreSQL (RW / RO)</div>
              <div className="mt-1 font-semibold text-slate-900">
                {health.postgres_rw && health.postgres_ro ? "Connected" : "Degraded"}
              </div>
              <div className="text-xs text-slate-500">
                rw={String(health.postgres_rw)}, ro={String(health.postgres_ro)}
              </div>
            </div>
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
              <div className="text-xs font-medium text-slate-500">ChromaDB Vector Index</div>
              <div className="mt-1 font-semibold text-slate-900">
                {health.chroma_available
                  ? `${formatNumericValue(health.chroma_chunks)} chunks`
                  : "Unavailable"}
              </div>
              <div className="text-xs text-slate-500">Persistent synchronized chunks</div>
            </div>
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
              <div className="text-xs font-medium text-slate-500">OCR Engine</div>
              <div className="mt-1 font-semibold text-slate-900">
                {health.ocr.available ? health.ocr.backend : "Unavailable"}
              </div>
              <div className="truncate text-xs text-slate-500">{health.ocr.message}</div>
            </div>
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
              <div className="text-xs font-medium text-slate-500">
                NER Checkpoints ({health.available_ner_models.length})
              </div>
              <div className="mt-1 flex flex-wrap gap-1">
                {health.available_ner_models.map((m) => (
                  <span
                    key={m}
                    className="rounded bg-white px-1.5 py-0.5 text-[11px] font-medium text-slate-700 ring-1 ring-slate-200"
                  >
                    {m}
                  </span>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="text-sm text-slate-500">Checking backend health...</div>
        )}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            Top Stores by Receipt Count
          </h2>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={storeData} margin={{ top: 8, right: 16, left: 0, bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="seller_name"
                  height={56}
                  tick={{ fontSize: 11 }}
                  interval={0}
                  angle={-15}
                  textAnchor="end"
                />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val) => formatNumericValue(val)} />
                <Bar dataKey="receipt_count" fill="#0f766e" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">Currency Distribution</h2>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={currencyData} margin={{ top: 8, right: 16, left: 0, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="currency" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val) => formatNumericValue(val)} />
                <Bar dataKey="count" fill="#2563eb" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Top Anomaly Flags</h2>
            <p className="text-xs text-slate-500">
              Click any flag below to inspect matching receipts in the Review Queue.
            </p>
          </div>
          <Link
            href="/documents"
            className="inline-flex items-center gap-1 text-xs font-medium text-teal-700 hover:text-teal-800"
          >
            View all receipts <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={anomalyData}
                layout="vertical"
                margin={{ top: 8, right: 20, left: 32, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="flag" width={160} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val) => formatNumericValue(val)} />
                <Bar
                  dataKey="count"
                  fill="#d97706"
                  radius={[0, 4, 4, 0]}
                  className="cursor-pointer"
                  onClick={(entry) => {
                    const flag = (entry as unknown as { flag?: string })?.flag;
                    if (flag) {
                      router.push(`/documents?anomaly_flag=${encodeURIComponent(flag)}`);
                    }
                  }}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="grid grid-cols-1 gap-2 self-start sm:grid-cols-2">
            {anomalyEntries.map(([flag, count]) => (
              <Link
                key={flag}
                href={`/documents?anomaly_flag=${encodeURIComponent(flag)}`}
                className="flex items-center justify-between rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs transition hover:border-teal-500 hover:bg-teal-50/40"
              >
                <span className="truncate font-medium text-slate-800">{flag}</span>
                <span className="ml-2 rounded bg-white px-2 py-0.5 font-semibold text-slate-700 ring-1 ring-slate-200">
                  {formatNumericValue(count)}
                </span>
              </Link>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

function KpiCard({
  label,
  value,
  sub,
  icon: Icon,
}: {
  label: string;
  value: string;
  sub?: string;
  icon: React.ComponentType<{ className?: string }>;
}) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</span>
        <Icon className="h-4 w-4 text-teal-700" />
      </div>
      <div className="mt-2 text-2xl font-bold text-slate-900">{value}</div>
      {sub ? <div className="mt-1 text-xs text-slate-500">{sub}</div> : null}
    </div>
  );
}
