/**
 * Frontend RBAC mirror — the UX gate (the BACKEND is the real gate).
 *
 * The role policy is fetched from /api/rbac/roles at startup, but we keep a
 * local copy of the distilled 5-role model here so:
 *   - the UI can render instantly without a network round-trip
 *   - canAccessTab / hasPermission are pure client-side functions for gating
 *
 * The active role is stored in Zustand (src/store/role.ts) and sent on every
 * API call via the X-Payflow-Role header (see api.ts).
 */

import type { RolePolicy, TabKey } from "./types";

/**
 * The distilled 5-role model. MUST match payflow/server/rbac.py.
 * If you change one, change the other — they are a pair (as in v1).
 */
export const ROLE_POLICIES: RolePolicy[] = [
  {
    key: "fraud_analyst",
    label: "Fraud Analyst",
    summary: "Investigates flagged accounts, gathers evidence, escalates.",
    tabs: ["overview", "investigations", "ask", "onboarding", "model", "knowledge-graph", "history"],
    permissions: ["overview:view", "investigate:view", "similar:view", "ask:use", "model:view", "kg:view"],
  },
  {
    key: "aml_analyst",
    label: "AML Analyst",
    summary: "Drafts STR rationale, deep-dives KYC vs behavior mismatches.",
    tabs: ["overview", "investigations", "ask", "onboarding", "model", "knowledge-graph", "history"],
    permissions: ["overview:view", "investigate:view", "similar:view", "ask:use", "model:view", "kg:view"],
  },
  {
    key: "compliance_officer",
    label: "Compliance Officer",
    summary: "Authorizes the SAR / FIU Evidence Package for filing.",
    tabs: ["overview", "investigations", "ask", "onboarding", "model", "knowledge-graph", "history"],
    permissions: [
      "overview:view", "investigate:view", "similar:view",
      "sar:generate", "sar:authorize", "ask:use", "model:view", "kg:view",
    ],
  },
  {
    key: "principal_officer",
    label: "Principal Officer (MLRO)",
    summary: "Signs off and disseminates the STR to FIU-IND.",
    tabs: ["overview", "investigations", "ask", "onboarding", "model", "knowledge-graph", "history"],
    permissions: [
      "overview:view", "investigate:view", "similar:view",
      "sar:generate", "sar:authorize", "sar:file", "ask:use", "model:view", "kg:view",
    ],
  },
  {
    key: "fraud_committee",
    label: "Fraud Committee",
    summary: "Full oversight — every tab, every action.",
    tabs: ["overview", "investigations", "ask", "onboarding", "model", "knowledge-graph", "history"],
    permissions: [
      "overview:view", "investigate:view", "similar:view",
      "sar:generate", "sar:authorize", "sar:file", "ask:use", "model:view", "kg:view",
    ],
  },
];

export const DEFAULT_ROLE = "fraud_analyst";

export const ALL_TABS: TabKey[] = ["overview", "investigations", "ask", "onboarding", "model", "knowledge-graph", "history"];

export function roleByKey(key: string | null | undefined): RolePolicy {
  if (!key) return ROLE_POLICIES[0];
  return ROLE_POLICIES.find((r) => r.key === key) ?? ROLE_POLICIES[0];
}

export function canAccessTab(role: RolePolicy, tab: TabKey): boolean {
  return role.tabs.includes(tab);
}

export function hasPermission(role: RolePolicy, permission: string): boolean {
  return role.permissions.includes(permission);
}

/** The first allowed tab for a role — used as the fallback when switching. */
export function defaultTabForRole(role: RolePolicy): TabKey {
  return role.tabs[0] ?? "overview";
}
