/**
 * Shared TypeScript types mirroring the backend serializers.
 * Kept in sync with payflow/server/serializers.py + rbac.py.
 */

export type RiskBand = "low" | "elevated" | "high";
export type Severity = "low" | "medium" | "high";

export interface Finding {
  rule: string;        // UPPER_SNAKE: INCOME_MISMATCH, STRUCTURING, ...
  severity: Severity;
  score: number;
  reason: string;
}

export interface MismatchView {
  account_id: number;
  suspicion_score: number;   // 0..100
  risk_band: RiskBand;
  findings: Finding[];
}

export interface CustomerProfile {
  account_id: number;
  customer_name: string;
  declared_occupation: string;
  declared_business_type: string;
  declared_monthly_income: number;
  declared_source_of_funds: string;
  declared_risk_appetite: string;
  kyc_date: string;
  mismatch_planted: boolean;
}

export interface ObservedBehavior {
  account_id: number;
  monthly_inflow: number;
  max_single_txn: number;
  typical_txn_size: number;
  n_transactions: number;
  distinct_counterparties: number;
  cross_border: boolean;
  structured_pattern: boolean;
  rapid_burst: boolean;
  active_months: number;
}

/** Shape from /api/accounts/{id}/subgraph — feeds the force-directed graph. */
export interface GraphNode {
  id: number;
  inflow: number;
  outflow: number;
  is_focal: boolean;
}
export interface GraphLink {
  source: number;
  target: number;
  amount: number;
  channel: string;
  is_fraud: boolean;
}
export interface Subgraph {
  focal_account_id: number;
  nodes: GraphNode[];
  links: GraphLink[];
  total_edges: number;
  truncated: boolean;
}

export interface Evidence {
  profile: CustomerProfile;
  behavior: ObservedBehavior | null;
  mismatch: MismatchView;
  suspicion_score: number;
  risk_band: RiskBand;
  subgraph?: Subgraph;
}

export interface TopAccount {
  account_id: number;
  risk_score: number;
  predicted_fraud: number;
}

export interface GenerationReport {
  accounts_total: number;
  accounts_fraud: number;
  accounts_fraud_fraction: number;
  transactions_total: number;
  transactions_fraud: number;
  transactions_fraud_fraction: number;
  fraud_txns_by_pattern?: Record<string, number>;
}

export interface SplitMetrics {
  split: string;
  pr_auc: number;
  roc_auc: number;
  precision_at_100: number;
  precision_at_1000: number;
  recall: number;
  precision: number;
  n_fraud: number;
  n_total: number;
  per_pattern_recall: Record<string, number>;
}
export interface ModelCard {
  best_val_pr_auc: number;
  splits: Record<string, SplitMetrics>;
}

export interface Overview {
  data: GenerationReport;
  model: ModelCard | null;
  flagged_accounts: number;
  scored: boolean;
}

/** Per-dataset GraphSAGE test metrics for the Overview control tower. */
export interface ModelTest {
  pr_auc: number;
  roc_auc: number;
  recall: number;
  precision: number;
  precision_at_100: number;
  n_fraud: number;
  n_total: number;
}
export interface DatasetModel {
  best_val_pr_auc: number | null;
  best_epoch: number | null;
  test: ModelTest;
}
export type ModelsMap = Record<string, DatasetModel>;

export interface IbmTypology {
  typology: string;
  count: number;
}

/** An IBM AML laundering case (real KG hub) for the Investigations tab. */
export interface IbmCase {
  account_id: number;
  typology: string;
  scenario: string;   // problem-statement scenario this case demonstrates
  priority: number;    // 1 = highest (matches the problem statement ordering)
  out_txns: number;
  in_txns: number;
  out_amount: number;
  in_amount: number;
  flagged: number;
  out_counterparties: number;
  in_counterparties: number;
  window_start: string | null;
  window_end: string | null;
}
export interface IbmCaseReport {
  account_id: number;
  typology: string;
  report: string;   // full FIU/STR markdown
  cached: boolean;
}

/** GLM-chosen, grounded visual evidence for an IBM case. */
export interface VizChart {
  type: "bar" | "line";
  title: string;
  insight: string;
  x_label: string;
  y_label: string;
  data: { label: string; value: number }[];
}
export interface CaseViz {
  account_id: number;
  typology?: string;
  charts: VizChart[];
  error?: string;
}

/** One connected knowledge graph (real Postgres KG) for the Overview box. */
export interface ConnectedKg {
  key: string;
  name: string;
  db: string;
  schema: string;
  description: string;
  engine: string;
  status: "connected" | "offline";
  accounts?: number;
  transactions?: number;
  edges?: number;
  fraud_transactions?: number;
  typologies?: number;
  features: string[];
  error?: string;
}

export interface PolicyRef {
  id: string;
  section: string;
  text: string;
  score: number;
}
export interface AskResult {
  question: string;
  intent: "semantic" | "topological" | "unknown";
  answer: string;
  policy_refs: PolicyRef[];
  subgraph_used: boolean;
  account_id: number | null;
}

/** RBAC role policy (mirrors backend rbac.py). */
export type TabKey = "overview" | "investigations" | "ask" | "onboarding" | "model" | "knowledge-graph" | "history";
export interface RolePolicy {
  key: string;
  label: string;
  summary: string;
  tabs: TabKey[];
  permissions: string[];
}

/** Knowledge-graph view (the ingestion pipeline's ontology + a live sample). */
export interface KgEntity {
  type: string;
  source_table: string;
  primary_key: string;
  description: string;
  attributes: string[];
}
export interface KgEdge {
  type: string;
  from: string;
  to: string;
  via: string;
  description: string;
}
export interface KgOntology {
  entities: KgEntity[];
  edges: KgEdge[];
  engine: string;
  store: string;
}
export interface KgSampleNode {
  id: number;
  label: string;
  is_fraud: number;
  is_focal: boolean;
  inflow: number;
  outflow: number;
}
export interface KgSampleLink {
  source: number;
  target: number;
  amount: number;
  channel: string;
  is_fraud: boolean;
}
export interface KgView {
  ontology: KgOntology;
  sample: { nodes: KgSampleNode[]; links: KgSampleLink[] };
  data_ready: boolean;
}
