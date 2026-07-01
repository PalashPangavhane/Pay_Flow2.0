/**
 * Compliance — the SAR / FIU Evidence Package generator. Pick a flagged
 * account, generate the GLM-grounded report, render it as a clean formal
 * regulatory document. Download as Markdown.
 *
 * RBAC: the backend only lets compliance_officer / principal_officer /
 * fraud_committee call sar:generate. The button reflects that — non-authorized
 * roles see a locked state explaining they can't file.
 */

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Api } from "../lib/api";
import { Panel, RiskBadge, State } from "../components/Primitives";
import { useRoleStore } from "../store/role";
import { hasPermission } from "../lib/rbac";
import { useT } from "../lib/i18n";

export function CompliancePage({ onPick }: { onPick: (id: number) => void }) {
  const role = useRoleStore((s) => s.role());
  const t = useT();
  const [input, setInput] = useState("");
  const [active, setActive] = useState<number | null>(null);
  const canFile = hasPermission(role, "sar:generate");

  const submit = () => {
    const id = parseInt(input.trim(), 10);
    if (!Number.isNaN(id)) {
      setActive(id);
      onPick(id);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex items-end justify-between gap-4">
        <div>
          <h1 className="text-lg font-semibold">{t("complianceTitle")}</h1>
          <p className="text-xs text-muted">
            {t("complianceSub")}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {!canFile && <span className="text-[11px] text-risk-elevated">🔒 {role.label} cannot file — switch role to Compliance+ to generate.</span>}
        </div>
      </div>

      <Panel>
        <div className="flex gap-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && submit()}
            placeholder="flagged account id"
            className="w-40 rounded-lg border border-border bg-surface px-3 py-2 font-mono text-sm text-text outline-none focus:border-accent"
          />
          <button onClick={submit} className="rounded-lg border border-border bg-surface px-4 py-2 text-sm text-text hover:border-accent">
            Load
          </button>
        </div>
      </Panel>

      {active !== null && <SarReport accountId={active} canFile={canFile} />}
    </div>
  );
}

function SarReport({ accountId, canFile }: { accountId: number; canFile: boolean }) {
  const t = useT();
  const [report, setReport] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Deterministic evidence preview (always available, no GLM).
  const { data: evidence } = useQuery({
    queryKey: ["investigate", accountId],
    queryFn: () => Api.investigate(accountId),
  });

  const generate = async () => {
    setLoading(true);
    setError("");
    setReport(null);
    try {
      const r = await Api.generateSar(accountId);
      setReport(r.report);
    } catch (e) {
      setError((e as Error).message + " — needs the GLM-5.2 endpoint.");
    } finally {
      setLoading(false);
    }
  };

  const download = () => {
    if (!report) return;
    const blob = new Blob([report], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `SAR_account_${accountId}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadPdf = () => {
    if (!report) return;
    import("../lib/pdf").then(({ exportSarPdf }) => exportSarPdf(accountId, report, evidence ?? undefined));
  };

  return (
    <div className="space-y-5">
      {/* Deterministic evidence summary */}
      {evidence && (
        <Panel title={t("evidenceSummary")} subtitle="Deterministic — the facts the report will be grounded on" right={
          <RiskBadge band={evidence.risk_band} />
        }>
          <div className="grid grid-cols-2 gap-4 text-sm md:grid-cols-4">
            <Fact k="Suspicion" v={`${Math.round(evidence.suspicion_score)}/100`} />
            <Fact k="Findings" v={String(evidence.mismatch.findings.length)} />
            <Fact k="Declared income" v={rupees(evidence.profile.declared_monthly_income)} />
            <Fact k="Observed inflow" v={rupees(evidence.behavior?.monthly_inflow ?? 0)} />
          </div>
        </Panel>
      )}

      {/* Generate button */}
      <div className="flex gap-3">
        <button
          onClick={generate}
          disabled={!canFile || loading}
          className="rounded-lg bg-accent px-5 py-2.5 text-sm font-medium text-white hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
          title={canFile ? "Generate the FIU Evidence Package via GLM-5.2" : "Your role cannot generate reports"}
        >
          {loading ? "Generating…" : t("generateSar")}
        </button>
        {report && (
          <>
            <button onClick={downloadPdf} className="rounded-lg bg-accent px-4 py-2.5 text-sm font-medium text-white hover:opacity-90">
              Download PDF
            </button>
            <button onClick={download} className="rounded-lg border border-border bg-surface px-4 py-2.5 text-sm text-text hover:border-accent">
              Download .md
            </button>
          </>
        )}
      </div>

      {error && <State status="error">{error}</State>}

      {/* Rendered report — formal document styling */}
      {report && (
        <Panel title="FIU Evidence Package" subtitle="Suspicious Activity Report — narrative grounded on deterministic facts">
          <article className="prose-invert max-w-none whitespace-pre-wrap rounded-lg bg-surface-2 p-6 font-serif text-sm leading-relaxed text-text">
            {report}
          </article>
        </Panel>
      )}
    </div>
  );
}

function Fact({ k, v }: { k: string; v: string }) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wide text-muted">{k}</div>
      <div className="mt-0.5 font-mono text-sm">{v}</div>
    </div>
  );
}

// rupees formatter local to this page (avoid extra import churn)
function rupees(n: number): string {
  return `₹${Math.round(n).toLocaleString("en-IN")}`;
}
