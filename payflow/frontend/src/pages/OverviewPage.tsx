/**
 * Overview — the control tower over the REAL connected knowledge graphs.
 * Leads with cross-KG scale, the IBM laundering-typology breakdown, and honest
 * per-dataset GraphSAGE detection quality (IBM / PaySim / synthetic benchmark).
 * The synthetic GraphSAGE demo is kept at the bottom, clearly labelled.
 */

import { useQuery } from "@tanstack/react-query";
import { Api } from "../lib/api";
import { compact, percent } from "../lib/format";
import { MetricCard, Panel, State } from "../components/Primitives";
import type { ConnectedKg } from "../lib/types";

export function OverviewPage() {
  const { data: kgData } = useQuery({
    queryKey: ["connected-kgs"],
    queryFn: Api.connectedKgs,
    refetchInterval: 30_000,
  });
  const kgs = kgData?.kgs ?? [];
  const connected = kgs.filter((k) => k.status === "connected");
  const totAccounts = sum(connected, (k) => k.accounts);
  const totTxns = sum(connected, (k) => k.transactions);
  const totFlagged = sum(connected, (k) => k.fraud_transactions);
  const totTypologies = connected.reduce((m, k) => Math.max(m, k.typologies ?? 0), 0);

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-lg font-semibold">Control tower</h1>
        <p className="text-xs text-muted">
          Live view over the connected knowledge graphs. Detection quality is reported per dataset —
          no single headline number.
        </p>
      </div>

      {/* Live connected knowledge graphs (real Postgres KGs) */}
      <ConnectedKgsBox />

      {/* Cross-KG totals (real) */}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <MetricCard
          label="Accounts (all KGs)"
          value={compact(totAccounts)}
          sub={`${connected.length} connected KG${connected.length === 1 ? "" : "s"}`}
          accent="var(--color-accent)"
        />
        <MetricCard label="Transactions" value={compact(totTxns)} sub="fund-flow edges" />
        <MetricCard
          label="Flagged transactions"
          value={compact(totFlagged)}
          sub="ground-truth fraud labels"
          accent="var(--color-risk-high)"
        />
        <MetricCard
          label="Laundering typologies"
          value={String(totTypologies)}
          sub="IBM AML (labelled)"
          accent="var(--color-risk-elevated)"
        />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Panel title="IBM AML — laundering typologies" subtitle="Fraud transactions by ground-truth typology (HI-Small patterns)">
          <IbmTypologyBars />
        </Panel>
        <Panel title="GraphSAGE detection quality" subtitle="Inductive GNN, per dataset — honest test-split numbers">
          <ModelPanel />
        </Panel>
      </div>

      {/* Priority cases → open in Investigations */}
      <Panel
        title="Priority IBM cases"
        subtitle="Open the Investigations tab for the full FIU / STR report"
      >
        <IbmCasesMini />
      </Panel>

    </div>
  );
}

function sum(arr: ConnectedKg[], f: (k: ConnectedKg) => number | undefined): number {
  return arr.reduce((a, k) => a + (f(k) ?? 0), 0);
}

// ─── connected KGs box (real Postgres KGs, live stats) ─────────────────────

function ConnectedKgsBox() {
  const { data, isLoading, isError } = useQuery({
    queryKey: ["connected-kgs"],
    queryFn: Api.connectedKgs,
    refetchInterval: 30_000,
  });
  const kgs = data?.kgs ?? [];
  return (
    <Panel
      title="Connected knowledge graphs"
      subtitle="Live databases ingested into ARGUS — real Postgres KGs (adaptive-kg · GLM-5.2)"
    >
      {isLoading ? (
        <State status="loading">Checking connected databases…</State>
      ) : isError || kgs.length === 0 ? (
        <p className="text-xs text-muted">No knowledge graphs connected.</p>
      ) : (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {kgs.map((kg) => {
            const online = kg.status === "connected";
            return (
              <div key={kg.key} className="rounded-xl border border-border bg-surface-2 p-4">
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <span
                      className="inline-block h-2.5 w-2.5 rounded-full"
                      style={{ background: online ? "var(--color-risk-low)" : "var(--color-risk-high)" }}
                      title={online ? "connected" : "offline"}
                    />
                    <span className="text-sm font-semibold">{kg.name}</span>
                    <span className="rounded-full bg-surface px-2 py-0.5 text-[10px] uppercase tracking-wide text-muted">
                      {online ? "live" : "offline"}
                    </span>
                  </div>
                  <span className="font-mono text-[11px] text-muted">{kg.db} · {kg.schema}</span>
                </div>
                <p className="mt-1 text-xs text-muted">{kg.description}</p>
                {online ? (
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {kg.features.map((f, i) => (
                      <span key={i} className="rounded-lg bg-surface px-2 py-1 text-[11px] text-foreground/90">
                        {f}
                      </span>
                    ))}
                  </div>
                ) : (
                  <p className="mt-2 text-[11px] text-risk-high">{kg.error ?? "unreachable"}</p>
                )}
              </div>
            );
          })}
        </div>
      )}
    </Panel>
  );
}

// ─── IBM typology breakdown ────────────────────────────────────────────────

function IbmTypologyBars() {
  const { data, isLoading } = useQuery({ queryKey: ["ibm-typologies"], queryFn: Api.ibmTypologies });
  if (isLoading) return <State status="loading" />;
  const rows = (data?.typologies ?? []).filter((x) => x.count > 0);
  if (!rows.length) return <p className="text-xs text-muted">IBM KG not connected.</p>;
  const max = Math.max(...rows.map((r) => r.count), 1);
  return (
    <div className="space-y-2">
      {rows.map((r) => (
        <div key={r.typology} className="flex items-center gap-3 text-xs">
          <span className="w-32 truncate text-muted">{r.typology.replace(/_/g, " ")}</span>
          <div className="h-5 flex-1 overflow-hidden rounded bg-surface-2">
            <div
              className="flex h-full items-center justify-end rounded px-2 text-[10px] text-white"
              style={{ width: `${(r.count / max) * 100}%`, background: "var(--color-accent)", minWidth: 40 }}
            >
              {r.count.toLocaleString("en-IN")}
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}

// ─── per-dataset GraphSAGE quality (real numbers) ──────────────────────────

const MODEL_ORDER = [
  { key: "ibm_aml", name: "IBM AML", note: "real data · account-level labels diffuse" },
  { key: "paysim", name: "PaySim", note: "real data · cash-out mule signal" },
  { key: "synthetic", name: "Synthetic", note: "benchmark · injected patterns" },
];

function ModelPanel() {
  const { data, isLoading } = useQuery({ queryKey: ["models"], queryFn: Api.models });
  if (isLoading) return <State status="loading" />;
  const models = data?.models ?? {};
  const present = MODEL_ORDER.filter((o) => models[o.key]);
  if (!present.length) return <p className="text-xs text-muted">No trained models found.</p>;
  return (
    <div className="space-y-2">
      {present.map((o) => {
        const t = models[o.key].test;
        const q =
          t.pr_auc > 0.85
            ? { t: "strong", c: "var(--color-risk-low)" }
            : t.pr_auc > 0.5
            ? { t: "moderate", c: "var(--color-risk-elevated)" }
            : { t: "weak", c: "var(--color-risk-high)" };
        return (
          <div key={o.key} className="rounded-lg bg-surface-2 p-3">
            <div className="mb-1.5 flex items-center justify-between">
              <div>
                <div className="text-sm font-semibold">{o.name}</div>
                <div className="text-[10px] text-muted">{o.note}</div>
              </div>
              <span
                className="rounded-full px-2 py-0.5 text-[10px] font-medium"
                style={{ background: q.c + "22", color: q.c }}
              >
                {q.t}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2 text-xs">
              <Stat label="Test PR-AUC" v={t.pr_auc.toFixed(3)} />
              <Stat label="ROC-AUC" v={t.roc_auc.toFixed(3)} />
              <Stat label="Recall" v={percent(t.recall, 0)} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

// ─── priority IBM cases (open in Investigations) ───────────────────────────

function IbmCasesMini() {
  const { data, isLoading } = useQuery({ queryKey: ["ibm-cases"], queryFn: Api.ibmCases });
  if (isLoading) return <State status="loading" />;
  const cases = data?.cases ?? [];
  if (!cases.length) return <p className="text-xs text-muted">IBM KG not connected.</p>;
  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="border-b border-border text-left text-[11px] uppercase tracking-wider text-muted">
          <th className="py-2 pr-4 font-medium">#</th>
          <th className="py-2 pr-4 font-medium">Scenario</th>
          <th className="py-2 pr-4 font-medium">Typology</th>
          <th className="py-2 pr-4 font-medium">Account</th>
          <th className="py-2 pr-4 font-medium">Flagged</th>
        </tr>
      </thead>
      <tbody>
        {cases.map((c) => (
          <tr key={c.account_id} className="border-b border-border/50 hover:bg-surface-2">
            <td className="py-2 pr-4 text-muted">{c.priority}</td>
            <td className="py-2 pr-4">{c.scenario}</td>
            <td className="py-2 pr-4">
              <span className="rounded-full bg-accent/15 px-2 py-0.5 text-[10px] text-accent">
                {c.typology.replace(/_/g, " ")}
              </span>
            </td>
            <td className="py-2 pr-4 font-mono text-xs">{c.account_id}</td>
            <td className="py-2 pr-4">{c.flagged}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Stat({ label, v }: { label: string; v: string }) {
  return (
    <div>
      <div className="text-[10px] uppercase text-muted">{label}</div>
      <div className="font-mono text-sm">{v}</div>
    </div>
  );
}
