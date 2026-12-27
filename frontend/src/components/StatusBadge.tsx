import type { QueryIntent } from "@/lib/types";

interface StatusBadgeProps {
  kind: "verification" | "reconciled" | "intent" | "doc_status";
  value: string | boolean | null | undefined;
}

export function StatusBadge({ kind, value }: StatusBadgeProps) {
  if (kind === "reconciled") {
    if (value === true) {
      return (
        <span className="inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
          Reconciled
        </span>
      );
    }
    if (value === false) {
      return (
        <span className="inline-flex items-center rounded-full bg-rose-50 px-2.5 py-0.5 text-xs font-medium text-rose-700 ring-1 ring-inset ring-rose-600/20">
          Mismatch
        </span>
      );
    }
    return (
      <span className="inline-flex items-center rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600 ring-1 ring-inset ring-slate-500/10">
        Uncheckable
      </span>
    );
  }

  if (kind === "intent") {
    const intent = String(value ?? "analytical") as QueryIntent;
    const styles: Record<QueryIntent, string> = {
      analytical: "bg-indigo-50 text-indigo-700 ring-indigo-600/20",
      semantic: "bg-teal-50 text-teal-700 ring-teal-600/20",
      hybrid: "bg-amber-50 text-amber-800 ring-amber-600/20",
    };
    return (
      <span
        className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wide ring-1 ring-inset ${
          styles[intent] ?? "bg-slate-100 text-slate-700 ring-slate-500/20"
        }`}
      >
        {intent}
      </span>
    );
  }

  const normalized = String(value ?? "pending").toLowerCase();
  if (normalized === "verified") {
    return (
      <span className="inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
        Verified
      </span>
    );
  }
  if (normalized === "needs_review") {
    return (
      <span className="inline-flex items-center rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-800 ring-1 ring-inset ring-amber-600/20">
        Needs Review
      </span>
    );
  }
  if (normalized === "rejected" || normalized === "failed") {
    return (
      <span className="inline-flex items-center rounded-full bg-rose-50 px-2.5 py-0.5 text-xs font-medium text-rose-700 ring-1 ring-inset ring-rose-600/20">
        {normalized}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700 ring-1 ring-inset ring-slate-500/20">
      {String(value ?? "Unverified")}
    </span>
  );
}
