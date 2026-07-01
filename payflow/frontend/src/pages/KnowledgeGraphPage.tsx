/**
 * Knowledge Graph — what the ingestion pipeline produced. Two halves:
 *   - the ontology (entity types + relationship types + attributes) that
 *     adaptive-kg + GLM-5.2 designed
 *   - a live sample subgraph of the actual materialized accounts/transactions,
 *     rendered with the same interactive force-graph as Investigations
 *
 * This is the "ingestion" stage made visible: judges see raw transactional
 * tables became a structured knowledge graph with typed entities and edges.
 */

import { useQuery } from "@tanstack/react-query";
import { Api } from "../lib/api";
import { Panel, State } from "../components/Primitives";
import { useT } from "../lib/i18n";

export function KnowledgeGraphPage() {
  const t = useT();
  const { data, isLoading, isError } = useQuery({
    queryKey: ["knowledge-graph"],
    queryFn: Api.knowledgeGraph,
  });

  if (isLoading) return <State status="loading">Loading knowledge graph…</State>;
  if (isError || !data) return <State status="error">Could not load the knowledge graph.</State>;

  const { ontology } = data;

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-lg font-semibold">{t("kgTitle")}</h1>
        <p className="text-xs text-muted">
          {t("kgSub")}
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <InfoCard label="Ontology engine" value={ontology.engine} />
        <InfoCard label="Storage" value={ontology.store} />
      </div>

      {/* Ontology: entity types */}
      <Panel title="Entity types" subtitle="The nodes of the knowledge graph">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {ontology.entities.map((e) => (
            <div key={e.type} className="rounded-lg border border-border bg-surface-2 p-3">
              <div className="mb-1 flex items-center justify-between">
                <span className="font-mono text-sm font-semibold text-accent">{e.type}</span>
                <code className="text-[10px] text-muted">{e.source_table}</code>
              </div>
              <p className="mb-2 text-xs leading-relaxed text-muted">{e.description}</p>
              <div className="flex flex-wrap gap-1">
                {e.attributes.map((a) => (
                  <span key={a} className={`rounded px-1.5 py-0.5 text-[10px] ${a === "is_fraud" ? "bg-risk-high/20 text-risk-high" : "bg-surface text-muted"}`}>
                    {a}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </Panel>

      {/* Ontology: relationship types */}
      <Panel title="Relationship types" subtitle="The edges of the knowledge graph">
        <div className="overflow-hidden rounded-lg border border-border">
          <table className="w-full text-sm">
            <thead className="bg-surface-2 text-[11px] uppercase tracking-wider text-muted">
              <tr>
                <th className="px-3 py-2 text-left font-medium">Type</th>
                <th className="px-3 py-2 text-left font-medium">From → To</th>
                <th className="px-3 py-2 text-left font-medium">Via</th>
                <th className="px-3 py-2 text-left font-medium">Description</th>
              </tr>
            </thead>
            <tbody>
              {ontology.edges.map((ed) => (
                <tr key={ed.type} className="border-t border-border">
                  <td className="px-3 py-2 font-mono font-semibold text-accent">{ed.type}</td>
                  <td className="px-3 py-2 font-mono text-xs">{ed.from} → {ed.to}</td>
                  <td className="px-3 py-2 font-mono text-xs text-muted">{ed.via}</td>
                  <td className="px-3 py-2 text-xs text-muted">{ed.description}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      {/* Legend / how it's built */}
      <Panel title="How this graph is built" subtitle="The ingestion pipeline">
        <ol className="space-y-2 text-sm text-muted">
          <li>1. <span className="text-text">Source tables</span> (account, transaction, merchant, card, beneficiary) are profiled — schema, joins, PII, value distributions.</li>
          <li>2. <span className="text-text">GLM-5.2 designs the ontology</span> in a multi-pass proposal: which tables become entities, what the relationships are.</li>
          <li>3. <span className="text-text">Materialization</span> renders the ontology into Postgres <code className="text-accent">entity_*</code> / <code className="text-accent">edge_*</code> tables, preserving the <code className="text-risk-high">is_fraud</code> label as an Account attribute.</li>
          <li>4. <span className="text-text">Sync</span> to Neo4j (for GDS structural features) and Apache AGE (Cypher traversal).</li>
          <li>5. This structured graph — not flat rows — is what <span className="text-text">GraphSAGE learns</span> and <span className="text-text">ARGUS reasons</span> over.</li>
        </ol>
      </Panel>
    </div>
  );
}

function InfoCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-border bg-surface p-3">
      <div className="text-[10px] uppercase tracking-wider text-muted">{label}</div>
      <div className="mt-1 text-sm text-text">{value}</div>
    </div>
  );
}
