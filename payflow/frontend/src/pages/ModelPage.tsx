/**
 * Model — the GraphSAGE model card. Defends the GNN to technical judges:
 * PR-AUC / ROC-AUC / precision@k per split, per-pattern recall (does it catch
 * rings vs chains vs cycles?), and the headline test metrics.
 */

import { useQuery } from "@tanstack/react-query";
import { Api } from "../lib/api";
import { percent } from "../lib/format";
import { MetricCard, Panel, State } from "../components/Primitives";
import { useT } from "../lib/i18n";
import {
  Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

export function ModelPage() {
  const t = useT();
  const { data: ov, isLoading, isError } = useQuery({
    queryKey: ["overview"],
    queryFn: Api.overview,
  });

  if (isLoading) return <State status="loading">Loading model metrics…</State>;
  if (isError || !ov?.model) return <State status="empty">No trained model yet — run `payflow train` to populate the model card.</State>;

  const model = ov.model;
  const test = model.splits.test;

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-lg font-semibold">{t("modelTitle")}</h1>
        <p className="text-xs text-muted">
          {t("modelSub")} Inductive — generalizes to unseen accounts.
        </p>
      </div>

      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <MetricCard label="Test PR-AUC" value={test.pr_auc.toFixed(3)} accent="var(--color-accent)" />
        <MetricCard label="Test ROC-AUC" value={test.roc_auc.toFixed(3)} />
        <MetricCard label="Precision @100" value={percent(test.precision_at_100, 1)} sub="of top-100 riskiest" />
        <MetricCard label="Recall" value={percent(test.recall, 1)} sub={`precision ${percent(test.precision, 1)}`} />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Per-split metrics table */}
        <Panel title="Per-split quality" subtitle="Fraud is rare — PR-AUC is the metric that matters">
          <div className="overflow-hidden rounded-lg border border-border">
            <table className="w-full text-sm">
              <thead className="bg-surface-2 text-[11px] uppercase tracking-wider text-muted">
                <tr>
                  <th className="px-3 py-2 text-left font-medium">Split</th>
                  <th className="px-3 py-2 text-right font-medium">PR-AUC</th>
                  <th className="px-3 py-2 text-right font-medium">ROC-AUC</th>
                  <th className="px-3 py-2 text-right font-medium">Recall</th>
                  <th className="px-3 py-2 text-right font-medium">Fraud</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(model.splits).map(([split, m]) => (
                  <tr key={split} className="border-t border-border">
                    <td className="px-3 py-2 font-medium capitalize">{split}</td>
                    <td className="px-3 py-2 text-right font-mono">{m.pr_auc.toFixed(4)}</td>
                    <td className="px-3 py-2 text-right font-mono">{m.roc_auc.toFixed(4)}</td>
                    <td className="px-3 py-2 text-right font-mono">{percent(m.recall, 1)}</td>
                    <td className="px-3 py-2 text-right text-muted">{m.n_fraud}/{m.n_total}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>

        {/* Per-pattern recall */}
        <Panel title="Per-pattern recall" subtitle="Does the model catch each fraud topology?">
          <PerPatternChart data={test.per_pattern_recall} />
        </Panel>
      </div>

      <Panel title="Anti-hallucination design" subtitle="Why a judge can trust the SAR output">
        <ul className="space-y-2 text-sm text-muted">
          <li>• <span className="text-text">Symbolic truth:</span> the fund-flow graph is the mathematical ground truth — every SAR amount/account comes from it, never invented.</li>
          <li>• <span className="text-text">Neuro narration:</span> GLM-5.2 only writes prose connecting the deterministic facts; it is instructed to say "Insufficient data" if a fact is missing.</li>
          <li>• <span className="text-text">Inductive scoring:</span> GraphSAGE generalizes to new accounts unseen in training — critical for live deployment.</li>
        </ul>
      </Panel>

      {/* Architecture + how GraphSAGE works */}
      <Panel title="How the model works" subtitle="Inductive GraphSAGE — learns neighbourhood aggregation, not node identity">
        <div className="space-y-3 text-sm leading-relaxed text-muted">
          <p>
            <span className="text-text">GraphSAGE</span> (Sample and Aggregate) is an <span className="text-text">inductive</span> graph neural network.
            Unlike transductive models (GCN) that can only score nodes present during training, GraphSAGE learns a set of
            <span className="text-text"> aggregation functions</span> — one per layer — that summarize a node's neighbourhood.
            At inference, those same functions score <span className="text-text">any new account</span> by walking its transaction graph,
            which is exactly what live fraud detection requires (new accounts appear constantly).
          </p>
          <p className="rounded-lg bg-surface-2 p-3 font-mono text-xs leading-relaxed">
            <span className="text-accent">architecture:</span> SAGEConv(13 → 256) → LeakyReLU → Dropout → SAGEConv(256 → 256) → SAGEConv(256 → 128) → Linear(128 → 2)<br/>
            <span className="text-accent">aggregation:</span> mean over each account's transaction neighbours<br/>
            <span className="text-accent">input features:</span> 13-dim per account (in/out degree, txn count, inflow/outflow totals, velocity, age, counterparty sprawl, high-risk-country flag)<br/>
            <span className="text-accent">loss:</span> class-weighted cross-entropy (fraud is ~3%, so the fraud class is up-weighted ~12x)<br/>
            <span className="text-accent">split:</span> inductive — test accounts are fully held out; no train↔test edges seen during training<br/>
            <span className="text-accent">why PR-AUC:</span> fraud is rare; accuracy is misleading (predict "always legit" = 97% accurate, useless). PR-AUC is the metric that reflects rare-class detection.
          </p>
          <p>
            The fraud topologies it learns to spot — <span className="text-text">mule rings</span> (star fan-in),
            <span className="text-text"> layering chains</span> (decaying multi-hop paths),
            <span className="text-text"> cycles</span> (money returning to origin), and
            <span className="text-text"> smurfing</span> (parallel sub-threshold edges) — each produce a distinct
            neighbourhood signature that GraphSAGE's aggregation learns to separate from legitimate activity.
          </p>
        </div>
      </Panel>

      {/* End-to-end pipeline */}
      <Panel title="The ARGUS pipeline" subtitle="From raw data to FIU report — the full process">
        <ol className="space-y-3 text-sm">
          {[
            ["Ingestion", "Synthetic fund-flow generator v2 (or IBM AML / PaySim loaders) produces labelled accounts + transactions with clean foreign keys. adaptive-kg + GLM-5.2 auto-designs the knowledge-graph ontology and materializes it."],
            ["Graph build", "Accounts become nodes, transactions become edges. 13-dimensional behavioural features per node (degree, velocity, in/out ratio…)."],
            ["Training", "Inductive GraphSAGE learns to separate fraud neighbourhoods from legit ones — class-weighted, early-stopped on validation PR-AUC."],
            ["Risk scoring", "Every account gets a P(fraud) risk score + a 128-dim embedding (for 'find accounts like this one' similarity search)."],
            ["ARGUS investigation", "For a flagged account: the deterministic mismatch detector compares its declared KYC vs observed flow; the k-hop subgraph traces where the money moved."],
            ["FIU report", "GLM-5.2 writes the SAR narrative, strictly grounded on the deterministic facts (graph path + mismatch findings + KYC). No hallucination — facts come from the engine, the LLM only narrates."],
          ].map(([title, body], i) => (
            <li key={i} className="flex gap-3">
              <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-accent-soft text-xs font-semibold text-accent">{i + 1}</span>
              <div>
                <span className="font-semibold text-text">{title}.</span>{" "}
                <span className="text-muted">{body}</span>
              </div>
            </li>
          ))}
        </ol>
      </Panel>

      {/* Tech stack */}
      <Panel title="Tech stack" subtitle="What PayFlow v2 / ARGUS is built on">
        <div className="grid grid-cols-1 gap-x-8 gap-y-4 text-sm md:grid-cols-2">
          <StackCol title="Intelligence (Python)" items={[
            ["GNN", "PyTorch + PyTorch Geometric (inductive GraphSAGE)"],
            ["Data", "Polars + NumPy (feature engineering)"],
            ["LLM", "GLM-5.2 via z.ai (OpenAI-compatible) — ontology design + SAR narrative"],
            ["Retrieval", "BGE-M3 embeddings (Ollama) + TF-IDF fallback for policy RAG"],
            ["Graph store", "Neo4j (synced from Postgres entity_/edge_ tables)"],
          ]} />
          <StackCol title="Pipeline & API" items={[
            ["Ingestion", "adaptive-kg — LLM-driven 7-pass ontology design + materialization"],
            ["KG store", "PostgreSQL + Apache AGE (Cypher)"],
            ["API", "FastAPI + Uvicorn (RBAC-gated JSON endpoints)"],
            ["Frontend", "React 18 + Vite + TypeScript + Tailwind v4"],
            ["State/data", "Zustand (role store) + TanStack Query"],
          ]} />
        </div>
      </Panel>
    </div>
  );
}

function StackCol({ title, items }: { title: string; items: [string, string][] }) {
  return (
    <div>
      <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-accent">{title}</h3>
      <dl className="space-y-1.5">
        {items.map(([k, v]) => (
          <div key={k} className="flex gap-2">
            <dt className="w-20 shrink-0 text-xs font-medium text-text">{k}</dt>
            <dd className="text-xs text-muted">{v}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function PerPatternChart({ data }: { data: Record<string, number> }) {
  const rows = Object.entries(data).map(([k, v]) => ({ name: k.replace(/_/g, " "), recall: Math.round(v * 100) }));
  if (rows.length === 0) return <p className="text-xs text-muted">No per-pattern breakdown available.</p>;
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={rows} margin={{ top: 4, right: 8, bottom: 4, left: -16 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
        <XAxis dataKey="name" tick={{ fill: "var(--color-muted)", fontSize: 11 }} />
        <YAxis domain={[0, 100]} tick={{ fill: "var(--color-muted)", fontSize: 11 }} />
        <Tooltip
          cursor={{ fill: "var(--color-surface-2)" }}
          contentStyle={{ background: "var(--color-surface)", border: "1px solid var(--color-border)", borderRadius: 8, fontSize: 12 }}
        />
        <Bar dataKey="recall" radius={[4, 4, 0, 0]}>
          {rows.map((r, i) => (
            <Cell key={i} fill={r.recall >= 80 ? "var(--color-risk-low)" : r.recall >= 50 ? "var(--color-risk-elevated)" : "var(--color-risk-high)"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
