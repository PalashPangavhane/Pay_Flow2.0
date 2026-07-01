/**
 * API client — thin fetch wrapper that attaches the X-Payflow-Role header from
 * the role store and types the responses. Routes go through the Vite dev proxy
 * (/api -> http://127.0.0.1:8000) so no CORS configuration is needed in dev.
 */

import type {
  AskResult, CaseViz, ConnectedKg, Evidence, IbmCase, IbmCaseReport, IbmTypology,
  KgView, ModelsMap, Overview, RolePolicy, Subgraph, TopAccount,
} from "./types";
import { useRoleStore } from "../store/role";

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const role = useRoleStore.getState().roleKey;
  const res = await fetch(path, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      "X-Payflow-Role": role,         // the RBAC header the backend enforces on
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail: unknown;
    try { detail = (await res.json())["detail"]; } catch { detail = res.statusText; }
    const err = new Error(`API ${res.status}: ${JSON.stringify(detail)}`) as Error & {
      status: number; detail: unknown;
    };
    err.status = res.status;
    err.detail = detail;
    throw err;
  }
  return res.json() as Promise<T>;
}

export const Api = {
  health: () => api<{ data_ready: boolean; checkpoint_loaded: boolean; n_accounts: number }>("/api/health"),
  roles: () => api<{ roles: RolePolicy[]; default: string }>("/api/rbac/roles"),
  overview: () => api<Overview>("/api/overview"),
  topAccounts: (k = 20) => api<{ accounts: TopAccount[]; k: number }>(`/api/accounts/top?k=${k}`),
  investigate: (id: number) => api<Evidence>(`/api/accounts/${id}/investigate`),
  subgraph: (id: number, maxDepth = 3) =>
    api<Subgraph>(`/api/accounts/${id}/subgraph?max_depth=${maxDepth}`),
  generateSar: (id: number) =>
    api<{ report: string; account_id: number }>(`/api/accounts/${id}/sar`, { method: "POST" }),
  ask: (question: string) =>
    api<AskResult>("/api/ask", { method: "POST", body: JSON.stringify({ question }) }),
  similar: (id: number, k = 10) =>
    api<{ similar: { account_id: number; similarity: number; risk_score: number }[] }>(
      `/api/accounts/${id}/similar?k=${k}`,
    ),
  connectedKgs: () => api<{ kgs: ConnectedKg[] }>("/api/connected-kgs"),
  ibmCases: () => api<{ cases: IbmCase[]; error?: string }>("/api/ibm/cases"),
  ibmCaseReport: (id: number) => api<IbmCaseReport>(`/api/ibm/cases/${id}/report`),
  ibmCaseViz: (id: number) => api<CaseViz>(`/api/ibm/cases/${id}/viz`),
  ibmCaseChat: (id: number, question: string, history: { role: string; content: string }[]) =>
    api<{ account_id: number; answer: string }>(`/api/ibm/cases/${id}/chat`, {
      method: "POST",
      body: JSON.stringify({ question, history }),
    }),
  models: () => api<{ models: ModelsMap }>("/api/models"),
  ibmTypologies: () => api<{ typologies: IbmTypology[]; error?: string }>("/api/ibm/typologies"),
  knowledgeGraph: () => api<KgView>("/api/knowledge-graph"),
  globalGraph: (n = 300) => api<KgView["sample"] & { data_ready?: boolean; n_flagged_seeds?: number }>(`/api/knowledge-graph/global?n=${n}`),
};
