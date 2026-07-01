/**
 * App shell — top bar (brand + role switcher), left nav rail (RBAC-gated tabs),
 * and the routed content area. The nav disables tabs the active role can't
 * access (defence-in-depth UX; the backend remains the real gate).
 */

import { type ReactNode } from "react";
import clsx from "clsx";
import { useRoleStore } from "../store/role";
import { canAccessTab } from "../lib/rbac";
import type { TabKey } from "../lib/types";
import { UnionBankLogo, FiuLogo } from "./BrandLogos";
import { useT } from "../lib/i18n";

interface NavItem {
  key: TabKey;
  labelKey: string;   // i18n key for the label
  icon: string;
  hintKey: string;    // i18n key for the tooltip
  rawLabel?: string;  // overrides labelKey (skip i18n)
  rawHint?: string;   // overrides hintKey
}

const NAV: NavItem[] = [
  { key: "overview", labelKey: "navOverview", icon: "▦", hintKey: "navHintOverview" },
  { key: "investigations", labelKey: "navInvestigations", icon: "⛓", hintKey: "navHintInvestigations" },
  { key: "knowledge-graph", labelKey: "navKnowledgeGraph", icon: "◈", hintKey: "navHintKnowledgeGraph" },
  { key: "ask", labelKey: "navAsk", icon: "✦", hintKey: "navHintAsk" },
  { key: "onboarding", labelKey: "", icon: "⊕", hintKey: "", rawLabel: "User Onboarding", rawHint: "Onboard users + RBAC access control" },
  { key: "model", labelKey: "navModel", icon: "≣", hintKey: "navHintModel" },
  { key: "history", labelKey: "", icon: "◷", hintKey: "", rawLabel: "History", rawHint: "Your usage history" },
];

export function Layout({
  active, onNavigate, children,
}: {
  active: TabKey;
  onNavigate: (t: TabKey) => void;
  children: ReactNode;
}) {
  const role = useRoleStore((s) => s.role());
  const t = useT();

  return (
    <div className="flex h-screen flex-col text-text">
      {/* Top bar — subtle gradient + bottom glow line */}
      <header className="relative flex items-center justify-between border-b border-border px-6 py-3">
        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-px bg-gradient-to-r from-transparent via-accent/40 to-transparent" />
        {/* PayFlow wordmark — centered in the banner */}
        <div className="absolute left-1/2 -translate-x-1/2 text-center">
          <h1 className="text-base font-bold leading-tight tracking-tight">
            Pay<span className="pf-gradient-text pf-text-glow">Flow</span>
          </h1>
          <p className="text-[10px] leading-tight text-muted">
            powered by <span className="font-semibold text-accent-2">ARGUS</span> · Neuro-Symbolic Fund Flow Intelligence
          </p>
        </div>

        {/* left spacer keeps the logos right-aligned */}
        <div className="h-10 w-10" />

        {/* Institutional co-branding — Union Bank of India × FIU-IND */}
        <div className="flex items-center gap-4">
          <div className="flex items-center rounded-xl bg-white/95 px-4 py-2.5 shadow-sm ring-1 ring-black/10">
            <UnionBankLogo height={30} />
          </div>
          <span className="text-sm text-muted-2">×</span>
          <div className="flex items-center rounded-xl bg-white/95 px-4 py-2.5 shadow-sm ring-1 ring-black/10">
            <FiuLogo height={30} />
          </div>
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden">
        {/* Left nav rail */}
        <nav className="flex w-60 shrink-0 flex-col space-y-1 border-r border-border bg-black/10 p-3">
          <p className="px-3 pb-1 pt-2 text-[10px] font-semibold uppercase tracking-wider text-muted-2">
            {t("navWorkspace")}
          </p>
          {NAV.map((item) => {
            const allowed = canAccessTab(role, item.key);
            const isActive = active === item.key;
            const label = item.rawLabel ?? t(item.labelKey as any);
            const hint = item.rawHint ?? t(item.hintKey as any);
            return (
              <button
                key={item.key}
                disabled={!allowed}
                onClick={() => allowed && onNavigate(item.key)}
                title={allowed ? hint : `Locked — ${role.label} cannot access ${label}`}
                className={clsx(
                  "pf-sheen group relative flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left text-[13px] font-medium transition-all duration-300",
                  isActive
                    ? "pf-chip text-text"
                    : allowed
                      ? "text-muted hover:-translate-y-0.5 hover:text-text"
                      : "cursor-not-allowed text-muted-2 opacity-40",
                )}
              >
                {/* Active left indicator — glossy gradient bar */}
                {isActive && (
                  <span className="absolute left-0 top-1/2 h-7 w-1 -translate-y-1/2 rounded-r-full bg-gradient-to-b from-accent to-accent-2 shadow-[0_0_10px_var(--color-accent-glow)]" />
                )}
                <span
                  className={clsx(
                    "flex h-7 w-7 items-center justify-center rounded-lg text-sm transition-all duration-300",
                    isActive
                      ? "bg-gradient-to-br from-accent to-accent-2 text-white shadow-lg shadow-accent/40"
                      : allowed
                        ? "pf-chip-ghost text-muted group-hover:scale-110 group-hover:text-accent"
                        : "",
                  )}
                >
                  {allowed ? item.icon : "🔒"}
                </span>
                {/* Tab label — gradient + glow when active */}
                <span className={clsx(
                  "tracking-wide transition-all duration-300",
                  isActive && "pf-gradient-text pf-text-glow font-semibold",
                )}>
                  {label}
                </span>
                {isActive && (
                  <span className="ml-auto h-1.5 w-1.5 rounded-full bg-accent shadow-[0_0_8px_var(--color-accent)]" />
                )}
              </button>
            );
          })}

          {/* User footer — pinned to the bottom of the rail */}
          <div className="mt-auto border-t border-border pt-3">
            <div className="pf-chip flex items-center gap-3 rounded-xl p-2.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-accent to-accent-2 text-sm font-bold text-white shadow-lg shadow-accent/40">
                P
              </div>
              <div className="min-w-0 leading-tight">
                <div className="truncate text-sm font-semibold text-text">Palash</div>
                <div className="truncate text-[10px] text-muted">State Manager · Union Bank</div>
              </div>
            </div>
          </div>
        </nav>

        {/* Content */}
        <main className="flex-1 overflow-auto p-6">
          <div key={active} className="pf-fade-up">{children}</div>
        </main>
      </div>
    </div>
  );
}
