"use client";

import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ChartSpec } from "@/lib/types";

const PALETTE = ["#0f766e", "#2563eb", "#d97706", "#7c3aed", "#dc2626", "#0891b2", "#4f46e5"];

export function formatNumericValue(value: unknown): string {
  if (value === null || value === undefined || value === "") return "—";
  if (typeof value === "number") {
    return new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);
  }
  const num = Number(value);
  if (!Number.isNaN(num) && String(value).trim() !== "") {
    return new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(num);
  }
  return String(value);
}

interface ChartRendererProps {
  spec: ChartSpec;
}

export function ChartRenderer({ spec }: ChartRendererProps) {
  const rows = spec.data ?? [];
  if (rows.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm text-slate-500">
        {spec.title}: no chart data returned.
      </div>
    );
  }

  const columns = Object.keys(rows[0]);
  const xKey = spec.x_column ?? columns[0];
  const yKeys = spec.y_columns.length > 0 ? spec.y_columns : columns.filter((c) => c !== xKey).slice(0, 1);

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-900">{spec.title}</h3>
        {spec.aggregation_note ? (
          <span className="text-xs text-slate-500">{spec.aggregation_note}</span>
        ) : null}
      </div>

      {spec.chart_type === "kpi" ? (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {Object.entries(rows[0]).map(([key, val]) => (
            <div key={key} className="rounded-lg border border-slate-100 bg-slate-50 p-3">
              <div className="text-xs font-medium uppercase tracking-wide text-slate-500">
                {key.replaceAll("_", " ")}
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">{formatNumericValue(val)}</div>
            </div>
          ))}
        </div>
      ) : spec.chart_type === "table" ? (
        <div className="max-h-72 overflow-auto rounded-lg border border-slate-200">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                {columns.map((col) => (
                  <th key={col} className="px-3 py-2 font-semibold">
                    {col}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {rows.slice(0, 50).map((row, idx) => (
                <tr key={idx} className="hover:bg-slate-50">
                  {columns.map((col) => (
                    <td key={col} className="whitespace-nowrap px-3 py-1.5 text-slate-700">
                      {typeof row[col] === "number"
                        ? formatNumericValue(row[col])
                        : String(row[col] ?? "—")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            {spec.chart_type === "bar" ? (
              <BarChart data={rows} margin={{ top: 8, right: 16, left: 4, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey={xKey} tick={{ fontSize: 11 }} interval={0} angle={-12} textAnchor="end" />
                <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => formatNumericValue(v)} />
                <Tooltip formatter={(val) => formatNumericValue(val)} />
                {yKeys.length > 1 ? <Legend /> : null}
                {yKeys.map((yKey, idx) => (
                  <Bar
                    key={yKey}
                    dataKey={yKey}
                    fill={PALETTE[idx % PALETTE.length]}
                    radius={[4, 4, 0, 0]}
                  />
                ))}
              </BarChart>
            ) : spec.chart_type === "line" ? (
              <LineChart data={rows} margin={{ top: 8, right: 16, left: 4, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey={xKey} tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => formatNumericValue(v)} />
                <Tooltip formatter={(val) => formatNumericValue(val)} />
                {yKeys.length > 1 ? <Legend /> : null}
                {yKeys.map((yKey, idx) => (
                  <Line
                    key={yKey}
                    type="monotone"
                    dataKey={yKey}
                    stroke={PALETTE[idx % PALETTE.length]}
                    strokeWidth={2.2}
                    dot={{ r: 3 }}
                  />
                ))}
              </LineChart>
            ) : spec.chart_type === "area" ? (
              <AreaChart data={rows} margin={{ top: 8, right: 16, left: 4, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey={xKey} tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => formatNumericValue(v)} />
                <Tooltip formatter={(val) => formatNumericValue(val)} />
                {yKeys.map((yKey, idx) => (
                  <Area
                    key={yKey}
                    type="monotone"
                    dataKey={yKey}
                    stroke={PALETTE[idx % PALETTE.length]}
                    fill={PALETTE[idx % PALETTE.length]}
                    fillOpacity={0.18}
                  />
                ))}
              </AreaChart>
            ) : spec.chart_type === "pie" ? (
              <PieChart>
                <Pie
                  data={rows}
                  dataKey={yKeys[0]}
                  nameKey={xKey}
                  cx="50%"
                  cy="50%"
                  outerRadius={95}
                  label={({ name, value }) => `${String(name ?? "")}: ${formatNumericValue(value)}`}
                >
                  {rows.map((_, idx) => (
                    <Cell key={idx} fill={PALETTE[idx % PALETTE.length]} />
                  ))}
                </Pie>
                <Tooltip formatter={(val) => formatNumericValue(val)} />
                <Legend />
              </PieChart>
            ) : (
              <ScatterChart margin={{ top: 8, right: 16, left: 4, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" dataKey={xKey} name={xKey} tick={{ fontSize: 11 }} />
                <YAxis type="number" dataKey={yKeys[0]} name={yKeys[0]} tick={{ fontSize: 11 }} />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} formatter={(val) => formatNumericValue(val)} />
                <Scatter data={rows} fill={PALETTE[0]} />
              </ScatterChart>
            )}
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
