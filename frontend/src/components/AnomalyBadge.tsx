interface AnomalyBadgeProps {
  flag: string;
}

const FLAG_STYLES: Record<string, string> = {
  MISSING_TOTAL: "bg-rose-50 text-rose-700 ring-rose-600/20",
  MATH_MISMATCH: "bg-rose-50 text-rose-700 ring-rose-600/20",
  SUBTOTAL_GT_TOTAL: "bg-orange-50 text-orange-800 ring-orange-600/20",
  LINE_SUM_MISMATCH: "bg-orange-50 text-orange-800 ring-orange-600/20",
  LINE_PRICE_MISMATCH: "bg-orange-50 text-orange-800 ring-orange-600/20",
  MISSING_DATE: "bg-amber-50 text-amber-800 ring-amber-600/20",
  INCOMPLETE_LINE_ITEMS: "bg-slate-100 text-slate-700 ring-slate-500/20",
  UNPAIRED_LINE_FIELD: "bg-slate-100 text-slate-700 ring-slate-500/20",
  PAYMENT_TOTAL_FILTERED: "bg-sky-50 text-sky-700 ring-sky-600/20",
  DUPLICATE_TOTAL_SPAN: "bg-sky-50 text-sky-700 ring-sky-600/20",
  OCR_UNAVAILABLE: "bg-slate-100 text-slate-600 ring-slate-400/20",
  CURRENCY_CONFLICT: "bg-purple-50 text-purple-700 ring-purple-600/20",
};

export function AnomalyBadge({ flag }: AnomalyBadgeProps) {
  const style = FLAG_STYLES[flag] ?? "bg-slate-100 text-slate-700 ring-slate-500/20";
  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium ring-1 ring-inset ${style}`}
    >
      {flag}
    </span>
  );
}
