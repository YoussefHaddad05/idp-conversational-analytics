"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  ChevronDown,
  ChevronRight,
  Loader2,
  MessageSquarePlus,
  Send,
  Sparkles,
  Trash2,
} from "lucide-react";
import { ChartRenderer, formatNumericValue } from "@/components/ChartRenderer";
import { StatusBadge } from "@/components/StatusBadge";
import {
  askChat,
  deleteChatSession,
  getChatSessionDetail,
  listChatSessions,
} from "@/lib/api";
import type {
  ChartSpec,
  ChatSessionOut,
  Citation,
  QueryIntent,
} from "@/lib/types";

interface DisplayTurn {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  intent?: QueryIntent | null;
  llmModel?: string | null;
  latencyMs?: number;
  error?: string | null;
  chartSpec?: ChartSpec | null;
  generatedSql?: string | null;
  sqlRows?: Array<Record<string, unknown>>;
  sqlRowCount?: number;
  citations?: Citation[];
  retrievedDocIds?: string[];
}

const DEMO_PROMPTS: Array<{ label: string; route: QueryIntent; question: string }> = [
  {
    label: "Top 5 Spend Stores",
    route: "analytical",
    question: "What are the top 5 stores by total spend?",
  },
  {
    label: "Receipts per Year",
    route: "analytical",
    question: "How many receipts were issued per year from 2014 to 2020?",
  },
  {
    label: "Breakfast & Coffee RAG",
    route: "semantic",
    question: "Find coffee shop or breakfast receipts and summarize what people ordered",
  },
  {
    label: "Hybrid Shell Canada",
    route: "hybrid",
    question: "Find Shell Canada receipts with MISSING_TOTAL and explain what items were bought",
  },
];

export default function ChatPage() {
  const [sessions, setSessions] = useState<ChatSessionOut[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [turns, setTurns] = useState<DisplayTurn[]>([]);
  const [question, setQuestion] = useState("");
  const [intentOverride, setIntentOverride] = useState<"auto" | QueryIntent>("auto");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshSessions = useCallback(async () => {
    try {
      const list = await listChatSessions(50);
      setSessions(list);
    } catch {
      // Leave sidebar empty cleanly if backend unreachable
    }
  }, []);

  useEffect(() => {
    void refreshSessions();
  }, [refreshSessions]);

  const loadSession = async (sessionId: string) => {
    setError(null);
    try {
      const detail = await getChatSessionDetail(sessionId);
      setActiveSessionId(detail.session.session_id);
      setTurns(
        detail.messages.map((m) => ({
          id: m.message_id,
          role: m.role,
          content: m.content,
          intent: m.routed_intent,
          generatedSql: m.generated_sql,
          chartSpec: m.chart_spec,
          retrievedDocIds: m.retrieved_doc_ids,
        })),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load chat session.");
    }
  };

  const startNewChat = () => {
    setActiveSessionId(null);
    setTurns([]);
    setError(null);
  };

  const handleDeleteSession = async (sessionId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await deleteChatSession(sessionId);
      if (activeSessionId === sessionId) {
        startNewChat();
      }
      await refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete session.");
    }
  };

  const sendQuestion = async (rawPrompt?: string) => {
    const prompt = (rawPrompt ?? question).trim();
    if (!prompt || sending) return;

    setSending(true);
    setError(null);
    if (!rawPrompt) setQuestion("");

    const optimisticUserId = `user-${Date.now()}`;
    setTurns((prev) => [...prev, { id: optimisticUserId, role: "user", content: prompt }]);

    try {
      const resp = await askChat({
        question: prompt,
        session_id: activeSessionId,
        intent_override: intentOverride === "auto" ? null : intentOverride,
      });
      setActiveSessionId(resp.session_id);
      setTurns((prev) => [
        ...prev,
        {
          id: resp.message_id ?? `ast-${Date.now()}`,
          role: "assistant",
          content: resp.answer,
          intent: resp.intent,
          llmModel: resp.llm_model,
          latencyMs: resp.latency_ms,
          error: resp.error,
          chartSpec: resp.chart_spec,
          generatedSql: resp.generated_sql,
          sqlRows: resp.sql_rows,
          sqlRowCount: resp.sql_row_count,
          citations: resp.citations,
          retrievedDocIds: resp.retrieved_doc_ids,
        },
      ]);
      await refreshSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Chat request failed.");
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <aside className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm lg:col-span-3">
        <button
          type="button"
          onClick={startNewChat}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-teal-700 px-3 py-2 text-sm font-medium text-white hover:bg-teal-800"
        >
          <MessageSquarePlus className="h-4 w-4" />
          New Chat
        </button>

        <div className="mt-4 text-xs font-semibold uppercase tracking-wide text-slate-500">
          Saved Sessions ({sessions.length})
        </div>
        <div className="mt-2 max-h-[560px] space-y-1.5 overflow-y-auto">
          {sessions.length === 0 ? (
            <div className="py-4 text-center text-xs text-slate-400">No persisted sessions yet</div>
          ) : (
            sessions.map((s) => (
              <div
                key={s.session_id}
                onClick={() => void loadSession(s.session_id)}
                className={`group flex cursor-pointer items-start justify-between gap-2 rounded-lg border px-2.5 py-2 text-xs transition ${
                  activeSessionId === s.session_id
                    ? "border-teal-600 bg-teal-50/60"
                    : "border-transparent hover:border-slate-200 hover:bg-slate-50"
                }`}
              >
                <div className="min-w-0 flex-1">
                  <div className="truncate font-medium text-slate-800">
                    {s.title || "Untitled conversation"}
                  </div>
                  <div className="mt-0.5 text-[11px] text-slate-400">
                    {s.message_count} msgs · {new Date(s.updated_at).toLocaleDateString()}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={(e) => void handleDeleteSession(s.session_id, e)}
                  className="text-slate-400 opacity-70 hover:text-rose-600 group-hover:opacity-100"
                  title="Delete session"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))
          )}
        </div>
      </aside>

      <section className="flex min-h-[680px] flex-col rounded-xl border border-slate-200 bg-white shadow-sm lg:col-span-9">
        <div className="border-b border-slate-200 px-5 py-4">
          <h1 className="text-lg font-bold text-slate-900">Conversational Analytics Workspace</h1>
          <p className="text-xs text-slate-500">
            3-way routing across read-only Text-to-SQL, ChromaDB semantic retrieval, and hybrid fusion.
          </p>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          {turns.length === 0 ? (
            <div className="mx-auto max-w-2xl py-8">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-800">
                <Sparkles className="h-4 w-4 text-teal-700" />
                Try a curated query across all 3 routes:
              </div>
              <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
                {DEMO_PROMPTS.map((demo) => (
                  <button
                    key={demo.label}
                    type="button"
                    onClick={() => void sendQuestion(demo.question)}
                    className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-left transition hover:border-teal-600 hover:bg-teal-50/40"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-slate-900">{demo.label}</span>
                      <StatusBadge kind="intent" value={demo.route} />
                    </div>
                    <p className="mt-1.5 text-xs text-slate-600">{demo.question}</p>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            turns.map((turn) =>
              turn.role === "user" ? (
                <div key={turn.id} className="flex justify-end">
                  <div className="max-w-2xl rounded-2xl bg-teal-700 px-4 py-2.5 text-sm text-white shadow-sm">
                    {turn.content}
                  </div>
                </div>
              ) : (
                <AssistantTurnCard key={turn.id} turn={turn} />
              ),
            )
          )}

          {sending ? (
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <Loader2 className="h-4 w-4 animate-spin text-teal-700" />
              Routing query and generating grounded answer...
            </div>
          ) : null}

          {error ? (
            <div className="flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          ) : null}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void sendQuestion();
          }}
          className="border-t border-slate-200 bg-slate-50 p-4"
        >
          <div className="flex flex-col gap-2 sm:flex-row">
            <select
              value={intentOverride}
              onChange={(e) => setIntentOverride(e.target.value as "auto" | QueryIntent)}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700"
            >
              <option value="auto">Intent: Auto</option>
              <option value="analytical">Analytical (SQL)</option>
              <option value="semantic">Semantic (RAG)</option>
              <option value="hybrid">Hybrid (SQL+RAG)</option>
            </select>
            <textarea
              rows={2}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void sendQuestion();
                }
              }}
              placeholder="Ask about spending, dates, currencies, anomalies, or receipt items..."
              className="flex-1 resize-none rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-teal-600 focus:outline-none"
            />
            <button
              type="submit"
              disabled={sending || !question.trim()}
              className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-teal-700 px-4 py-2 text-sm font-medium text-white hover:bg-teal-800 disabled:opacity-50"
            >
              <Send className="h-4 w-4" />
              Send
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}

const INLINE_MD_RE = /(\*\*[^*\n]+\*\*|`[^`\n]+`|\*[^*\n]+\*)/g;

function renderInlineMarkdown(text: string): React.ReactNode {
  return text.split("\n").map((line, lineIdx, allLines) => {
    const tokens = line.split(INLINE_MD_RE);
    return (
      <span key={lineIdx}>
        {tokens.map((part, partIdx) => {
          if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
            return (
              <strong key={partIdx} className="font-semibold text-slate-900">
                {part.slice(2, -2)}
              </strong>
            );
          }
          if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
            return (
              <code
                key={partIdx}
                className="rounded bg-slate-200/70 px-1 py-0.5 font-mono text-xs text-slate-900"
              >
                {part.slice(1, -1)}
              </code>
            );
          }
          if (part.startsWith("*") && part.endsWith("*") && part.length > 2) {
            return (
              <em key={partIdx} className="italic text-slate-700">
                {part.slice(1, -1)}
              </em>
            );
          }
          return <span key={partIdx}>{part}</span>;
        })}
        {lineIdx < allLines.length - 1 ? "\n" : null}
      </span>
    );
  });
}

function AssistantTurnCard({ turn }: { turn: DisplayTurn }) {
  const [showSql, setShowSql] = useState(false);

  return (
    <div className="space-y-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4">
      <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
        {turn.intent ? <StatusBadge kind="intent" value={turn.intent} /> : null}
        {turn.llmModel ? <span>{turn.llmModel}</span> : null}
        {turn.latencyMs !== undefined ? <span>· {Math.round(turn.latencyMs)} ms</span> : null}
      </div>

      {turn.error ? (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
          {turn.error}
        </div>
      ) : null}

      <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
        {renderInlineMarkdown(turn.content)}
      </div>

      {turn.chartSpec ? <ChartRenderer spec={turn.chartSpec} /> : null}

      {turn.generatedSql ? (
        <div className="rounded-lg border border-slate-200 bg-white">
          <button
            type="button"
            onClick={() => setShowSql((s) => !s)}
            className="flex w-full items-center justify-between px-3 py-2 text-xs font-semibold text-slate-700"
          >
            <span>
              Generated SQL &amp; Results
              {turn.sqlRowCount !== undefined ? ` (${turn.sqlRowCount} rows)` : ""}
            </span>
            {showSql ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
          </button>
          {showSql ? (
            <div className="space-y-2 border-t border-slate-200 p-3">
              <pre className="overflow-x-auto rounded bg-slate-900 p-2.5 font-mono text-[11px] text-slate-100">
                {turn.generatedSql}
              </pre>
              {turn.sqlRows && turn.sqlRows.length > 0 ? (
                <div className="max-h-56 overflow-auto rounded border border-slate-200">
                  <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                    <thead className="bg-slate-50 text-slate-600">
                      <tr>
                        {Object.keys(turn.sqlRows[0]).map((col) => (
                          <th key={col} className="px-2.5 py-1.5 font-semibold">
                            {col}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 bg-white">
                      {turn.sqlRows.slice(0, 20).map((row, idx) => (
                        <tr key={idx}>
                          {Object.keys(turn.sqlRows![0]).map((col) => (
                            <td key={col} className="whitespace-nowrap px-2.5 py-1 text-slate-700">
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
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}

      {turn.citations && turn.citations.length > 0 ? (
        <div>
          <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Citations
          </div>
          <div className="flex flex-wrap gap-1.5">
            {turn.citations.map((cit, idx) => (
              <Link
                key={`${cit.doc_id}-${idx}`}
                href={`/documents/${cit.doc_id}`}
                target="_blank"
                className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-700 hover:border-teal-600 hover:text-teal-800"
              >
                <span className="font-semibold">[Source {idx + 1}]</span>
                <span>{cit.seller_name ?? cit.sample_id ?? cit.doc_id.slice(0, 8)}</span>
                {cit.score !== null ? (
                  <span className="text-slate-400">({cit.score.toFixed(2)})</span>
                ) : null}
              </Link>
            ))}
          </div>
        </div>
      ) : turn.retrievedDocIds && turn.retrievedDocIds.length > 0 ? (
        <div>
          <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Referenced Documents
          </div>
          <div className="flex flex-wrap gap-1.5">
            {turn.retrievedDocIds.slice(0, 8).map((did) => (
              <Link
                key={did}
                href={`/documents/${did}`}
                target="_blank"
                className="rounded-full border border-slate-200 bg-white px-2.5 py-0.5 text-xs text-slate-700 hover:border-teal-600"
              >
                {did.slice(0, 8)}
              </Link>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
}
