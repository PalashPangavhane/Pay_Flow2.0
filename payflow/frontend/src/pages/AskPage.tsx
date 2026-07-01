/**
 * GraphRAG Ask — Claude-web-style chat. Multi-turn conversation: the user's
 * questions and ARGUS's grounded answers stack as bubbles; the composer is
 * pinned at the bottom. ARGUS routes each question (semantic → policy vector
 * store, topological → graph subgraph) and cites policy rules inline.
 */

import { useEffect, useRef, useState } from "react";
import { Api } from "../lib/api";
import { useT } from "../lib/i18n";
import { logHistory } from "../store/history";
import type { AskResult } from "../lib/types";

const SUGGESTED = [
  "What is our policy on structuring and smurfing?",
  "How do we detect mule accounts and layering?",
  "Trace the funds from account 402 and tell me if the behaviour matches the customer profile",
];

type Msg =
  | { role: "user"; text: string }
  | { role: "assistant"; result: AskResult }
  | { role: "assistant"; error: string };

export function AskPage() {
  const t = useT();
  const [q, setQ] = useState("");
  const [messages, setMessages] = useState<Msg[]>([]);
  const [loading, setLoading] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const ask = async (question: string) => {
    if (!question.trim() || loading) return;
    logHistory("ask", `GraphRAG: "${question.trim().slice(0, 90)}"`);
    setMessages((m) => [...m, { role: "user", text: question }]);
    setQ("");
    setLoading(true);
    try {
      const r = await Api.ask(question);
      setMessages((m) => [...m, { role: "assistant", result: r }]);
    } catch (e) {
      setMessages((m) => [
        ...m,
        { role: "assistant", error: (e as Error).message + " — needs the GLM-5.2 endpoint (AKG_LLM_*)." },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const empty = messages.length === 0;

  return (
    <div className="mx-auto flex max-w-3xl flex-col">
      {empty ? (
        <div className="flex min-h-[60vh] flex-col items-center justify-center text-center">
          <h1 className="text-xl font-semibold">{t("askTitle")}</h1>
          <p className="mt-1 max-w-md text-xs text-muted">{t("askSub")}</p>
          <div className="mt-6 flex w-full max-w-md flex-col gap-2">
            {SUGGESTED.map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => ask(s)}
                className="rounded-xl border border-border bg-surface px-4 py-3 text-left text-xs text-muted transition hover:border-accent hover:text-text"
              >
                {s}
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div className="space-y-4 pb-28 pt-1">
          {messages.map((m, i) => (
            <ChatBubble key={i} msg={m} />
          ))}
          {loading && (
            <div className="flex justify-start">
              <div className="rounded-2xl bg-surface-2 px-4 py-2.5 text-sm text-muted">ARGUS is reasoning…</div>
            </div>
          )}
          <div ref={endRef} />
        </div>
      )}

      {/* composer pinned to the bottom of the scroll area */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask(q);
        }}
        className="sticky bottom-0 flex gap-2 border-t border-border bg-surface/80 py-3 backdrop-blur"
      >
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder={t("askPlaceholder")}
          className="flex-1 rounded-xl border border-border bg-surface px-4 py-3 text-sm text-text outline-none focus:border-accent"
        />
        <button
          type="submit"
          disabled={loading}
          className="rounded-xl bg-accent px-5 py-3 text-sm font-medium text-white hover:opacity-90 disabled:opacity-50"
        >
          {loading ? "…" : "Ask"}
        </button>
      </form>
    </div>
  );
}

function ChatBubble({ msg }: { msg: Msg }) {
  if (msg.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl bg-accent px-4 py-2.5 text-sm leading-relaxed text-white">
          {msg.text}
        </div>
      </div>
    );
  }
  if ("error" in msg) {
    return (
      <div className="flex justify-start">
        <div className="max-w-[85%] rounded-2xl border border-risk-high/40 bg-surface-2 px-4 py-2.5 text-sm text-risk-high">
          {msg.error}
        </div>
      </div>
    );
  }
  const r = msg.result;
  return (
    <div className="flex justify-start">
      <div className="max-w-[90%] rounded-2xl bg-surface-2 px-4 py-3">
        <div className="mb-1.5">
          <span className="rounded-full bg-accent-soft px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-accent">
            {r.intent}
            {r.subgraph_used ? " · graph" : ""}
          </span>
        </div>
        <p className="whitespace-pre-wrap text-sm leading-relaxed text-text">{r.answer}</p>
        {r.policy_refs.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1.5">
            {r.policy_refs.map((p) => (
              <span
                key={p.id}
                title={p.text}
                className="rounded border border-border bg-surface px-2 py-0.5 text-[11px] text-muted"
              >
                [{p.section}]
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
