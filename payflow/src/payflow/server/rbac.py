"""RBAC for the PayFlow operational console.

Distilled from the previous PayFlow's 16-role model down to **5 roles** that
map cleanly onto the ARGUS / FIU investigation workflow. The old 16-role
matrix made the UI cluttered and hard for judges to parse in a demo; this
version keeps the workflow story (investigate → draft → authorize → file)
while staying legible.

Roles and their place in the FIU pipeline:
    fraud_analyst      investigate, gather evidence, flag accounts      (default)
    aml_analyst        draft STR rationale, deep-dive mismatch detail
    compliance_officer authorize the SAR / FIU Evidence Package filing
    principal_officer  MLRO — sign off + disseminate to FIU-IND
    fraud_committee    full oversight — all actions, all tabs

Enforcement mirrors v1's pattern: the active role arrives via the
``X-Payflow-Role`` HTTP header (the UI sets it from the role switcher). Each
sensitive endpoint declares a required permission; the FastAPI dependency
resolves the role and raises 403 if it lacks the permission. The frontend
mirrors the same policy for UX gating (disabled tabs / hidden buttons) — but
the BACKEND is the real gate, exactly as v1 did it.

Note: header-supplied role is a prototype shortcut (v1 used the same). A real
deployment would bind the role to an authenticated session; the policy + guard
code is identical either way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ─── permissions ──────────────────────────────────────────────────────────
# `domain:action` vocabulary, kept small and legible. Each endpoint declares
# one of these via the `require_permission` dependency.

PERMISSIONS = (
    "overview:view",        # see the dashboard / aggregate stats / top-risk list
    "investigate:view",     # open an account's evidence (KYC, behavior, mismatch, subgraph)
    "similar:view",         # embedding similarity search
    "sar:generate",         # generate the GLM-grounded SAR narrative (costly + sensitive)
    "sar:authorize",        # approve a SAR for filing (compliance gate)
    "sar:file",             # disseminate / sign off to FIU (MLRO gate)
    "ask:use",              # GraphRAG question answering
    "model:view",           # model card (metrics, training curve)
    "kg:view",              # knowledge-graph ontology + sample subgraph
)


# ─── roles ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Role:
    key: str
    label: str
    summary: str
    tabs: tuple[str, ...]                      # sidebar tabs this role can open
    permissions: frozenset[str]                # what this role can DO


# The sidebar tabs. Each role declares a subset.
ALL_TABS = ("overview", "investigations", "ask", "compliance", "model", "knowledge-graph")

_ROLES: dict[str, Role] = {}


def _role(key, label, summary, tabs, permissions) -> Role:
    r = Role(key, label, summary, tuple(tabs), frozenset(permissions))
    _ROLES[key] = r
    return r


FRAUD_ANALYST = _role(
    "fraud_analyst", "Fraud Analyst",
    "Investigates flagged accounts, gathers evidence, escalates.",
    tabs=("overview", "investigations", "ask", "model", "knowledge-graph"),
    permissions=("overview:view", "investigate:view", "similar:view",
                 "ask:use", "model:view", "kg:view"),
)

AML_ANALYST = _role(
    "aml_analyst", "AML Analyst",
    "Drafts STR rationale, deep-dives KYC vs behavior mismatches.",
    tabs=("overview", "investigations", "ask", "compliance", "model", "knowledge-graph"),
    permissions=("overview:view", "investigate:view", "similar:view",
                 "ask:use", "model:view", "kg:view"),
    # Note: can VIEW the compliance tab to draft, but cannot sar:authorize/file.
)

COMPLIANCE_OFFICER = _role(
    "compliance_officer", "Compliance Officer",
    "Authorizes the SAR / FIU Evidence Package for filing.",
    tabs=("overview", "investigations", "ask", "compliance", "model", "knowledge-graph"),
    permissions=("overview:view", "investigate:view", "similar:view",
                 "sar:generate", "sar:authorize", "ask:use", "model:view", "kg:view"),
)

PRINCIPAL_OFFICER = _role(
    "principal_officer", "Principal Officer (MLRO)",
    "Signs off and disseminates the STR to FIU-IND.",
    tabs=("overview", "investigations", "ask", "compliance", "model", "knowledge-graph"),
    permissions=("overview:view", "investigate:view", "similar:view",
                 "sar:generate", "sar:authorize", "sar:file", "ask:use", "model:view", "kg:view"),
)

FRAUD_COMMITTEE = _role(
    "fraud_committee", "Fraud Committee",
    "Full oversight — every tab, every action.",
    tabs=ALL_TABS,
    permissions=frozenset(PERMISSIONS),
)


DEFAULT_ROLE = "fraud_analyst"


def get_role(key: str | None) -> Role:
    """Resolve a role key (None / unknown -> default). Never raises — the FastAPI
    dependency raises 403 for an *unknown* role string, but internal callers
    that pass None get the safe default."""
    if not key or key not in _ROLES:
        return _ROLES[DEFAULT_ROLE]
    return _ROLES[key]


def all_roles() -> list[Role]:
    """Ordered role list for the switcher UI."""
    return [
        FRAUD_ANALYST, AML_ANALYST, COMPLIANCE_OFFICER,
        PRINCIPAL_OFFICER, FRAUD_COMMITTEE,
    ]


def role_profile(role: Role) -> dict:
    """Serialize a role for the /api/rbac/roles endpoint."""
    return {
        "key": role.key,
        "label": role.label,
        "summary": role.summary,
        "tabs": list(role.tabs),
        "permissions": sorted(role.permissions),
    }


# ─── FastAPI enforcement ──────────────────────────────────────────────────

ROLE_HEADER = "x-payflow-role"


class RoleError(Exception):
    """Raised on an unknown role string (HTTP layer maps this to 403)."""

    def __init__(self, role: str):
        super().__init__(f"unknown role: {role!r}")
        self.role = role


def resolve_role_from_header(header_value: str | None) -> Role:
    """Resolve the role from the X-Payflow-Role header.

    - missing/empty header -> DEFAULT_ROLE (prototype convenience, like v1)
    - unknown role string  -> raises RoleError (-> 403)
    """
    if not header_value or not header_value.strip():
        return _ROLES[DEFAULT_ROLE]
    key = header_value.strip()
    if key not in _ROLES:
        raise RoleError(key)
    return _ROLES[key]


def has_permission(role: Role, permission: str) -> bool:
    return permission in role.permissions


def can_access_tab(role: Role, tab: str) -> bool:
    return tab in role.tabs
