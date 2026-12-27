"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import {
  BarChart3,
  FileSearch,
  LayoutDashboard,
  MessageSquareText,
  UploadCloud,
} from "lucide-react";
import { getHealth } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/upload", label: "Upload", icon: UploadCloud },
  { href: "/documents", label: "Review Queue", icon: FileSearch },
  { href: "/chat", label: "Analytics Chat", icon: MessageSquareText },
  { href: "/benchmarks", label: "Benchmarks", icon: BarChart3 },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const res = await getHealth();
        if (active) {
          setHealth(res);
          setOffline(false);
        }
      } catch {
        if (active) {
          setOffline(true);
        }
      }
    };
    void poll();
    const id = setInterval(() => {
      void poll();
    }, 30000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, []);

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 md:flex-row">
      <aside className="flex w-full shrink-0 flex-col border-b border-slate-200 bg-white md:w-64 md:border-b-0 md:border-r">
        <div className="flex items-center gap-3 border-b border-slate-200 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-teal-700 text-sm font-bold text-white shadow-sm">
            DM
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-slate-900">DocuMind AI</div>
            <div className="text-xs text-slate-500">IDP &amp; Receipt Analytics</div>
          </div>
        </div>

        <nav className="flex flex-1 flex-row gap-1 overflow-x-auto px-3 py-3 md:flex-col">
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const isActive =
              href === "/"
                ? pathname === "/"
                : pathname === href || pathname.startsWith(`${href}/`);
            return (
              <Link
                key={href}
                href={href}
                className={`flex items-center gap-2.5 whitespace-nowrap rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-teal-50 text-teal-800 ring-1 ring-inset ring-teal-700/15"
                    : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="hidden border-t border-slate-200 px-4 py-3 text-xs md:block">
          <div className="flex items-center justify-between">
            <span className="font-medium text-slate-600">API Status</span>
            {offline ? (
              <span className="inline-flex items-center gap-1.5 font-medium text-rose-700">
                <span className="h-2 w-2 rounded-full bg-rose-500" />
                Offline
              </span>
            ) : health?.status === "ok" ? (
              <span className="inline-flex items-center gap-1.5 font-medium text-emerald-700">
                <span className="h-2 w-2 rounded-full bg-emerald-500" />
                Healthy
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 font-medium text-amber-700">
                <span className="h-2 w-2 rounded-full bg-amber-500" />
                Checking
              </span>
            )}
          </div>
          {health ? (
            <div className="mt-1.5 space-y-0.5 text-[11px] text-slate-500">
              <div>Chroma: {health.chroma_chunks.toLocaleString()} chunks</div>
              <div>OCR: {health.ocr.available ? health.ocr.backend : "Unavailable"}</div>
              <div>Models: {health.available_ner_models.length} loaded</div>
            </div>
          ) : null}
        </div>
      </aside>

      <main className="flex-1 overflow-x-hidden">
        <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">{children}</div>
      </main>
    </div>
  );
}
