/**
 * Investigations — the ARGUS "wow moment". Pick an account → 3-panel view:
 *   - KYC vs Observed (declared vs actual — the mismatch made visual)
 *   - Findings list (each becomes a SAR bullet)
 *   - Interactive force-graph of the fund flow
 * + suspicion gauge. This is the page judges remember.
 */

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Api } from "../lib/api";
import { logHistory } from "../store/history";
import type { IbmCase } from "../lib/types";
import { compact, rupees } from "../lib/format";
import { FundFlowGraph } from "../components/FundFlowGraph";
import { Panel, RiskGauge, SeverityBadge, State } from "../components/Primitives";

export function InvestigationsPage({
  accountId,
}: {
  accountId: number | null;
  onPick?: (id: number) => void;
}) {
  return (
    <div className="space-y-5">
      {/* Real KG fraud cases + full FIU reports, each chattable. */}
      <IbmCaseFiles />

      {/* Synthetic ARGUS investigation — shown only when opened from the
          Overview benchmark table (the manual account-id box is removed). */}
      {accountId !== null && <InvestigationView accountId={accountId} />}
    </div>
  );
}

function InvestigationView({ accountId }: { accountId: number }) {
  const { data, isLoading, isError, error } = useQuery({
    queryKey: ["investigate", accountId],
    queryFn: () => Api.investigate(accountId),
  });

  if (isLoading) return <State status="loading">Building evidence for account {accountId}…</State>;
  if (isError) {
    const e = error as Error & { status?: number };
    return (
      <State status="error">
        {e.status === 404 ? `Account ${accountId} not found.` : `Investigation failed: ${e.message}`}
      </State>
    );
  }
  if (!data) return <State status="empty" />;

  const { profile, behavior, mismatch, subgraph } = data;

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
      {/* Left: gauge + KYC + behavior */}
      <div className="space-y-5">
        <Panel title="Suspicion assessment" subtitle="Deterministic ARGUS mismatch score">
          <RiskGauge score={mismatch.suspicion_score} band={mismatch.risk_band} />
        </Panel>

        <Panel title="Declared profile (KYC)" subtitle="What the customer claims">
          <dl className="space-y-1.5 text-sm">
            <Field k="Name" v={profile.customer_name} />
            <Field k="Occupation" v={profile.declared_occupation} />
            <Field k="Income / mo" v={rupees(profile.declared_monthly_income)} />
            <Field k="Source of funds" v={profile.declared_source_of_funds} />
            <Field k="Risk appetite" v={profile.declared_risk_appetite} />
          </dl>
        </Panel>

        {behavior && (
          <Panel title="Observed behavior" subtitle="What the graph actually shows">
            <dl className="space-y-1.5 text-sm">
              <Field k="Inflow / mo" v={rupees(behavior.monthly_inflow)} highlight={behavior.monthly_inflow > profile.declared_monthly_income * 10} />
              <Field k="Max single txn" v={rupees(behavior.max_single_txn)} />
              <Field k="Typical txn" v={rupees(behavior.typical_txn_size)} />
              <Field k="Counterparties" v={behavior.distinct_counterparties.toLocaleString("en-IN")} />
              <Field k="Cross-border" v={behavior.cross_border ? "Yes (HK/SG/AE)" : "No"} highlight={behavior.cross_border} />
              <Field k="Structuring" v={behavior.structured_pattern ? "Detected" : "—"} highlight={behavior.structured_pattern} />
              <Field k="Rapid burst" v={behavior.rapid_burst ? "Detected" : "—"} highlight={behavior.rapid_burst} />
            </dl>
          </Panel>
        )}
      </div>

      {/* Middle: findings */}
      <div className="space-y-5">
        <Panel title="Behavioral discrepancies" subtitle="The contradictions ARGUS found">
          {mismatch.findings.length === 0 ? (
            <p className="text-xs text-muted">No discrepancies detected against the declared profile.</p>
          ) : (
            <div className="space-y-3">
              {mismatch.findings.map((f, i) => (
                <div key={i} className="rounded-lg border border-border bg-surface-2 p-3">
                  <div className="mb-1.5 flex items-center justify-between gap-2">
                    <SeverityBadge severity={f.severity} />
                    <code className="text-[10px] text-muted">{f.rule}</code>
                  </div>
                  <p className="text-xs leading-relaxed text-text">{f.reason}</p>
                </div>
              ))}
            </div>
          )}
        </Panel>

        <Panel title="Account stats" pad>
          <div className="grid grid-cols-2 gap-3 text-center">
            <MiniStat k="Transactions" v={behavior ? compact(behavior.n_transactions) : "—"} />
            <MiniStat k="Active months" v={behavior ? behavior.active_months.toFixed(1) : "—"} />
          </div>
        </Panel>
      </div>

      {/* Right: the graph */}
      <div className="space-y-5">
        <Panel title="Fund-flow subgraph" subtitle="k-hop trace — drag nodes to explore" pad={false}>
          <div className="p-3">
            {subgraph ? (
              <FundFlowGraph data={subgraph} />
            ) : (
              <p className="p-4 text-xs text-muted">Subgraph unavailable.</p>
            )}
          </div>
        </Panel>
      </div>
    </div>
  );
}

function Field({ k, v, highlight }: { k: string; v: string; highlight?: boolean }) {
  return (
    <div className="flex items-start justify-between gap-3">
      <dt className="shrink-0 text-xs text-muted">{k}</dt>
      <dd className={"text-right text-xs " + (highlight ? "font-semibold text-risk-high" : "text-text")}>{v}</dd>
    </div>
  );
}
function MiniStat({ k, v }: { k: string; v: string }) {
  return (
    <div>
      <div className="text-lg font-semibold">{v}</div>
      <div className="text-[10px] uppercase tracking-wide text-muted">{k}</div>
    </div>
  );
}

// ─── IBM AML FIU case files (real KG) ──────────────────────────────────────

/* eslint-disable @typescript-eslint/no-explicit-any */
const mdComponents = {
  h1: (p: any) => <h1 className="mt-4 mb-1 text-base font-semibold text-text" {...p} />,
  h2: (p: any) => <h2 className="mt-4 mb-1 text-sm font-semibold text-text" {...p} />,
  h3: (p: any) => <h3 className="mt-3 mb-1 text-sm font-semibold text-accent" {...p} />,
  p: (p: any) => <p className="my-2 text-xs leading-relaxed text-text/90" {...p} />,
  ul: (p: any) => <ul className="my-2 list-disc space-y-1 pl-5 text-xs" {...p} />,
  ol: (p: any) => <ol className="my-2 list-decimal space-y-1 pl-5 text-xs" {...p} />,
  li: (p: any) => <li className="text-xs leading-relaxed" {...p} />,
  strong: (p: any) => <strong className="font-semibold text-text" {...p} />,
  code: (p: any) => <code className="rounded bg-surface-2 px-1 font-mono text-[11px]" {...p} />,
  table: (p: any) => (
    <div className="my-2 overflow-x-auto">
      <table className="w-full border-collapse text-[11px]" {...p} />
    </div>
  ),
  th: (p: any) => <th className="border border-border bg-surface-2 px-2 py-1 text-left font-medium" {...p} />,
  td: (p: any) => <td className="border border-border px-2 py-1" {...p} />,
};

function IbmCaseFiles() {
  const [selected, setSelected] = useState<number | null>(null);
  const { data, isLoading } = useQuery({ queryKey: ["ibm-cases"], queryFn: Api.ibmCases });
  const cases = data?.cases ?? [];

  return (
    <Panel
      title="IBM AML — FIU case files"
      subtitle="Click to open for the full FIU / STR report."
    >
      {isLoading ? (
        <State status="loading">Loading IBM cases…</State>
      ) : cases.length === 0 ? (
        <p className="text-xs text-muted">No IBM cases available (is the KG connected?).</p>
      ) : (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
          {/* case list: single column, scrollable */}
          <div className="max-h-[640px] space-y-2 overflow-y-auto pr-1 lg:col-span-1">
            {cases.map((c) => (
              <CaseCard
                key={c.account_id}
                c={c}
                active={c.account_id === selected}
                onClick={() => {
                  setSelected(c.account_id);
                  logHistory(
                    "investigation",
                    `Opened FIU case — account ${c.account_id} (${c.typology.replace(/_/g, " ")})`,
                  );
                }}
              />
            ))}
          </div>
          {/* report viewer: takes 2/3 of the width */}
          <div className="min-h-[500px] rounded-xl border border-border bg-surface-2 p-4 lg:col-span-2">
            {selected === null ? (
              <p className="text-xs text-muted">
                Select a case on the left to open its GLM-5.2 FIU / STR evidence package,
                grounded strictly on the account's real fund-flow subgraph.
              </p>
            ) : (
              <IbmReportViewer accountId={selected} />
            )}
          </div>
        </div>
      )}
    </Panel>
  );
}

function CaseCard({ c, active, onClick }: { c: IbmCase; active: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={
        "block w-full rounded-lg border p-3 text-left transition " +
        (active ? "border-accent bg-surface" : "border-border bg-surface hover:border-accent/60")
      }
    >
      <div className="flex items-center justify-between gap-2">
        <span className="rounded-full bg-accent/15 px-2 py-0.5 text-[10px] font-medium text-accent">
          #{c.priority} · {c.typology.replace(/_/g, " ")}
        </span>
        <span className="font-mono text-[11px] text-muted">acct {c.account_id}</span>
      </div>
      <p className="mt-1.5 text-xs font-medium text-text">{c.scenario}</p>
      <p className="mt-1 text-[11px] text-muted">
        {c.out_txns} out → {c.out_counterparties} payees · {c.in_txns} in · {c.flagged} flagged
      </p>
    </button>
  );
}

function IbmReportViewer({ accountId }: { accountId: number }) {
  const { data, isLoading, isError, error } = useQuery({
    queryKey: ["ibm-report", accountId],
    queryFn: () => Api.ibmCaseReport(accountId),
  });
  if (isLoading) return <State status="loading">Generating FIU report (GLM-5.2)…</State>;
  if (isError) return <State status="error">Report failed: {(error as Error).message}</State>;
  if (!data) return null;
  return (
    <div>
      <div className="mb-3 flex items-center justify-between border-b border-border pb-2">
        <span className="text-xs font-semibold text-text">FIU / STR — account {data.account_id}</span>
        <span className="rounded-full bg-accent/15 px-2 py-0.5 text-[10px] text-accent">
          {data.typology.replace(/_/g, " ")}
        </span>
      </div>
      <CaseCharts accountId={accountId} />
      <div className="max-h-[600px] overflow-y-auto pr-1">
        <ReactMarkdown remarkPlugins={[remarkGfm]} components={mdComponents}>
          {data.report}
        </ReactMarkdown>
      </div>
      <ReportChat key={accountId} accountId={accountId} />
    </div>
  );
}

const tooltipStyle = {
  background: "var(--color-surface-2)",
  border: "1px solid var(--color-border)",
  borderRadius: 8,
  fontSize: 11,
  color: "var(--color-text)",
};

function fmtNum(v: number): string {
  if (v >= 1_000_000) return (v / 1_000_000).toFixed(1) + "M";
  if (v >= 1_000) return (v / 1_000).toFixed(0) + "K";
  return String(v);
}

function CaseCharts({ accountId }: { accountId: number }) {
  const { data, isLoading } = useQuery({
    queryKey: ["ibm-viz", accountId],
    queryFn: () => Api.ibmCaseViz(accountId),
  });
  if (isLoading) {
    return <div className="mb-4 border-b border-border pb-4 text-[11px] text-muted">Building visual evidence…</div>;
  }
  const charts = data?.charts ?? [];
  if (!charts.length) return null;
  return (
    <div className="mb-4 space-y-3 border-b border-border pb-4">
      <div className="text-[11px] font-semibold uppercase tracking-wide text-muted">Visual evidence</div>
      {charts.map((c, i) => (
        <div key={i} className="rounded-xl border border-border bg-surface p-3">
          <div className="mb-1.5 text-xs font-semibold text-text">{c.title}</div>
          <div style={{ width: "100%", height: 175 }}>
            <ResponsiveContainer>
              {c.type === "line" ? (
                <LineChart data={c.data} margin={{ top: 5, right: 14, bottom: 0, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
                  <XAxis dataKey="label" tick={{ fontSize: 10, fill: "var(--color-muted)" }} />
                  <YAxis tickFormatter={fmtNum} tick={{ fontSize: 10, fill: "var(--color-muted)" }} width={44} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => v.toLocaleString("en-IN")} />
                  <Line type="monotone" dataKey="value" stroke="var(--color-accent)" strokeWidth={2} dot={false} />
                </LineChart>
              ) : (
                <BarChart data={c.data} margin={{ top: 5, right: 14, bottom: 0, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
                  <XAxis dataKey="label" tick={{ fontSize: 9, fill: "var(--color-muted)" }} interval={0} angle={-15} textAnchor="end" height={44} />
                  <YAxis tickFormatter={fmtNum} tick={{ fontSize: 10, fill: "var(--color-muted)" }} width={44} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => v.toLocaleString("en-IN")} />
                  <Bar dataKey="value" fill="var(--color-accent)" radius={[3, 3, 0, 0]} />
                </BarChart>
              )}
            </ResponsiveContainer>
          </div>
          {c.insight && <div className="mt-1.5 text-[11px] leading-relaxed text-muted">{c.insight}</div>}
        </div>
      ))}
    </div>
  );
}

function ReportChat({ accountId }: { accountId: number }) {
  const [messages, setMessages] = useState<{ role: "user" | "assistant"; content: string }[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);

  const send = async () => {
    const q = input.trim();
    if (!q || busy) return;
    logHistory("chat", `Asked FIU report ${accountId}: "${q.slice(0, 80)}"`);
    const history = messages;
    setMessages((m) => [...m, { role: "user", content: q }]);
    setInput("");
    setBusy(true);
    try {
      const res = await Api.ibmCaseChat(accountId, q, history);
      setMessages((m) => [...m, { role: "assistant", content: res.answer }]);
    } catch (e) {
      setMessages((m) => [...m, { role: "assistant", content: "⚠ " + (e as Error).message }]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="mt-4 border-t border-border pt-3">
      <div className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-muted">
        Ask about this report
      </div>
      {messages.length > 0 && (
        <div className="mb-2 max-h-56 space-y-2 overflow-y-auto">
          {messages.map((m, i) => (
            <div key={i} className={m.role === "user" ? "text-right" : ""}>
              <span
                className={
                  "inline-block max-w-[90%] rounded-lg px-2.5 py-1.5 text-xs leading-relaxed " +
                  (m.role === "user" ? "bg-accent/20 text-text" : "bg-surface text-text/90")
                }
              >
                {m.content}
              </span>
            </div>
          ))}
          {busy && <div className="text-[11px] text-muted">ARGUS is thinking…</div>}
        </div>
      )}
      <div className="flex gap-2">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
          placeholder="Ask a follow-up: why is this suspicious? what should the officer do?"
          className="flex-1 rounded-lg border border-border bg-surface px-3 py-2 text-xs text-text outline-none focus:border-accent"
        />
        <button
          type="button"
          onClick={send}
          disabled={busy}
          className="rounded-lg bg-accent px-3 py-2 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50"
        >
          Ask
        </button>
      </div>
    </div>
  );
}
