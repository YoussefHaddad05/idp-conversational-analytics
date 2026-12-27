"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { ArrowUpDown } from "lucide-react";
import { formatNumericValue } from "@/components/ChartRenderer";
import { getBenchmarks } from "@/lib/api";
import type { BenchmarkModelOut, BenchmarksResponse } from "@/lib/types";

type SortField =
  | "micro_f1"
  | "macro_f1"
  | "micro_precision"
  | "micro_recall"
  | "avg_latency_ms"
  | "param_count"
  | "checkpoint_size_mb";

export default function BenchmarksPage() {
  const [data, setData] = useState<BenchmarksResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sortBy, setSortBy] = useState<SortField>("micro_f1");
  const [sortDesc, setSortDesc] = useState(true);

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const res = await getBenchmarks();
        if (active) setData(res);
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : "Failed to load benchmarks.");
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, []);

  const models = useMemo(() => {
    const base = [...(data?.models ?? [])];
    base.sort((a, b) => {
      const av = a[sortBy] ?? 0;
      const bv = b[sortBy] ?? 0;
      return sortDesc ? Number(bv) - Number(av) : Number(av) - Number(bv);
    });
    return base;
  }, [data, sortBy, sortDesc]);

  const entityKeys = useMemo(() => {
    const seen = new Set<string>();
    for (const m of models) {
      for (const k of Object.keys(m.per_entity ?? {})) {
        seen.add(k);
      }
    }
    return Array.from(seen);
  }, [models]);

  const maxPerEntity = useMemo(() => {
    const maxMap: Record<string, number> = {};
    for (const entity of entityKeys) {
      let best = 0;
      for (const m of models) {
        const f1 = m.per_entity[entity]?.f1 ?? 0;
        if (f1 > best) best = f1;
      }
      maxMap[entity] = best;
    }
    return maxMap;
  }, [entityKeys, models]);

  const chartData = models.map((m) => ({
    model_name: m.model_name,
    micro_f1: Number((m.micro_f1 * 100).toFixed(2)),
    macro_f1: Number((m.support_filtered_macro_f1 * 100).toFixed(2)),
    latency_ms: Number((m.avg_latency_ms ?? 0).toFixed(2)),
    size_mb: Number((m.checkpoint_size_mb ?? 0).toFixed(2)),
  }));

  const toggleSort = (field: SortField) => {
    if (sortBy === field) {
      setSortDesc((d) => !d);
    } else {
      setSortBy(field);
      setSortDesc(field !== "avg_latency_ms");
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            NLP Model Benchmark Lab
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Strict `seqeval` (IOB2) entity-level evaluation on WildReceipt{" "}
            <span className="font-semibold">{data?.split_mode ?? "official"}</span> test split (472
            receipts).
          </p>
        </div>
        <div className="rounded-lg border border-teal-200 bg-teal-50 px-3.5 py-2 text-xs font-semibold text-teal-800">
          {models.length} evaluated models locked (WildReceipt official split)
        </div>
      </div>

      {error ? (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            Micro-F1 vs. Support-Filtered Macro-F1 (%)
          </h2>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model_name" tick={{ fontSize: 11 }} />
                <YAxis domain={[60, 100]} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val) => `${formatNumericValue(val)}%`} />
                <Legend />
                <Bar dataKey="micro_f1" name="Micro-F1 (%)" fill="#0f766e" radius={[4, 4, 0, 0]} />
                <Bar dataKey="macro_f1" name="SF-Macro-F1 (%)" fill="#2563eb" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            Inference Latency (ms/doc) vs. Micro-F1 (%)
          </h2>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 12, right: 20, left: 4, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="latency_ms"
                  name="Latency (ms/doc)"
                  padding={{ left: 14, right: 14 }}
                  tick={{ fontSize: 11 }}
                />
                <YAxis type="number" dataKey="micro_f1" name="Micro-F1 (%)" domain={[78, 98]} tick={{ fontSize: 11 }} />
                <ZAxis dataKey="size_mb" range={[70, 260]} name="Size (MB)" />
                <Tooltip content={<LatencyScatterTooltip />} cursor={{ strokeDasharray: "3 3" }} />
                <Scatter name="Models" data={chartData} fill="#d97706" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
            <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-600">
              <tr>
                <th className="px-4 py-3">Model</th>
                <SortHeader label="Micro-F1" field="micro_f1" onClick={toggleSort} />
                <SortHeader label="SF-Macro-F1" field="macro_f1" onClick={toggleSort} />
                <SortHeader label="Precision" field="micro_precision" onClick={toggleSort} />
                <SortHeader label="Recall" field="micro_recall" onClick={toggleSort} />
                <SortHeader label="Latency (ms)" field="avg_latency_ms" onClick={toggleSort} />
                <SortHeader label="Params" field="param_count" onClick={toggleSort} />
                <SortHeader label="Size (MB)" field="checkpoint_size_mb" onClick={toggleSort} />
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {models.map((m: BenchmarkModelOut) => (
                <tr key={m.model_name} className="hover:bg-slate-50">
                  <td className="px-4 py-3 font-semibold text-slate-900">{m.model_name}</td>
                  <td className="px-4 py-3 font-semibold text-teal-800">
                    {(m.micro_f1 * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3">{(m.support_filtered_macro_f1 * 100).toFixed(2)}%</td>
                  <td className="px-4 py-3">{(m.micro_precision * 100).toFixed(2)}%</td>
                  <td className="px-4 py-3">{(m.micro_recall * 100).toFixed(2)}%</td>
                  <td className="px-4 py-3">{m.avg_latency_ms?.toFixed(2) ?? "—"}</td>
                  <td className="px-4 py-3">
                    {m.param_count ? m.param_count.toLocaleString() : "—"}
                  </td>
                  <td className="px-4 py-3">{m.checkpoint_size_mb?.toFixed(2) ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {entityKeys.length > 0 ? (
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
          <div className="border-b border-slate-200 px-5 py-3">
            <h2 className="text-sm font-semibold text-slate-900">
              Per-Entity F1 Breakdown Across WildReceipt Labels
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 font-semibold text-slate-600">
                <tr>
                  <th className="px-3 py-2.5">Entity</th>
                  {models.map((m) => (
                    <th key={m.model_name} className="px-3 py-2.5">
                      {m.model_name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {entityKeys.map((entity) => (
                  <tr key={entity}>
                    <td className="px-3 py-2 font-semibold text-slate-800">{entity}</td>
                    {models.map((m) => {
                      const f1 = m.per_entity[entity]?.f1;
                      const isBest =
                        f1 !== undefined && Math.abs(f1 - (maxPerEntity[entity] ?? 0)) < 1e-6;
                      return (
                        <td
                          key={m.model_name}
                          className={`px-3 py-2 ${
                            isBest
                              ? "bg-emerald-50 font-bold text-emerald-800"
                              : f1 !== undefined && f1 >= 0.85
                                ? "bg-teal-50/40 text-slate-800"
                                : "text-slate-600"
                          }`}
                        >
                          {f1 !== undefined ? `${(f1 * 100).toFixed(1)}%` : "—"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}
    </div>
  );
}

function LatencyScatterTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: Array<{
    payload?: {
      model_name: string;
      micro_f1: number;
      latency_ms: number;
      size_mb: number;
    };
  }>;
}) {
  if (!active || !payload?.length || !payload[0]?.payload) return null;
  const point = payload[0].payload;
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs shadow-md">
      <div className="font-bold text-slate-900">{point.model_name}</div>
      <div className="mt-1 space-y-0.5 text-slate-600">
        <div>Micro-F1: {point.micro_f1.toFixed(2)}%</div>
        <div>Avg Latency: {point.latency_ms.toFixed(2)} ms/doc</div>
        <div>Model Size: {point.size_mb.toFixed(2)} MB</div>
      </div>
    </div>
  );
}

function SortHeader({
  label,
  field,
  onClick,
}: {
  label: string;
  field: SortField;
  onClick: (field: SortField) => void;
}) {
  return (
    <th className="px-4 py-3">
      <button
        type="button"
        onClick={() => onClick(field)}
        className="inline-flex items-center gap-1 hover:text-slate-900"
      >
        {label}
        <ArrowUpDown className="h-3 w-3" />
      </button>
    </th>
  );
}
