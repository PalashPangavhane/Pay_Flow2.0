/**
 * Reusable UI primitives — the design-system atoms. Kept small and consistent
 * so the console reads as one product (the previous PayFlow felt like random
 * widgets glued together; this enforces a single visual vocabulary).
 */

import { type ReactNode } from "react";
import clsx from "clsx";
import { riskColor, severityColor } from "../lib/format";
import type { RiskBand, Severity } from "../lib/types";

/** A surface card with the standard padding + border. Glassy + hover lift. */
export function Panel({
  title, subtitle, right, children, className, pad = true,
}: {
  title?: ReactNode; subtitle?: ReactNode; right?: ReactNode;
  children: ReactNode; className?: string; pad?: boolean;
}) {
  return (
    <section
      className={clsx(
        "pf-glass rounded-2xl border border-border bg-surface shadow-lg shadow-black/30",
        "transition-colors duration-200 hover:border-border-soft",
        pad && "p-5",
        className,
      )}
    >
      {(title || right) && (
        <header className="mb-4 flex items-start justify-between gap-4">
          <div>
            {title && (
              <h2 className="flex items-center gap-2 text-sm font-semibold tracking-wide text-text">
                <span className="h-3.5 w-1 rounded-full bg-gradient-to-b from-accent to-accent-2" />
                {title}
              </h2>
            )}
            {subtitle && <p className="mt-1 pl-3 text-xs text-muted">{subtitle}</p>}
          </div>
          {right}
        </header>
      )}
      {children}
    </section>
  );
}

/** A big-number metric card for the overview control tower. Gradient glow. */
export function MetricCard({
  label, value, sub, accent, hint,
}: {
  label: string; value: ReactNode; sub?: ReactNode;
  accent?: string; hint?: string;
}) {
  return (
    <div
      className="pf-glass group relative overflow-hidden rounded-2xl border border-border bg-surface p-4 shadow-lg shadow-black/30 transition-transform duration-200 hover:-translate-y-0.5"
      style={accent ? { boxShadow: `0 8px 30px -12px ${accent}40, inset 0 1px 0 rgba(255,255,255,0.04)` } : undefined}
    >
      {/* Accent corner glow */}
      {accent && (
        <div
          className="pointer-events-none absolute -right-6 -top-6 h-20 w-20 rounded-full opacity-40 blur-2xl transition-opacity group-hover:opacity-70"
          style={{ background: accent }}
        />
      )}
      <div className="relative flex items-center justify-between">
        <span className="text-[11px] font-medium uppercase tracking-wider text-muted">{label}</span>
        {accent && <span className="h-2 w-2 rounded-full shadow-sm" style={{ background: accent, boxShadow: `0 0 8px ${accent}` }} title={hint} />}
      </div>
      <div className="relative mt-2 bg-gradient-to-r from-text to-text-dim bg-clip-text text-2xl font-semibold text-transparent">{value}</div>
      {sub && <div className="relative mt-1 text-xs text-muted">{sub}</div>}
    </div>
  );
}

/** Severity pill (high/medium/low) for findings. */
export function SeverityBadge({ severity }: { severity: Severity }) {
  const color = severityColor(severity);
  return (
    <span
      className="inline-flex items-center rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide"
      style={{ color, background: `${color}22`, border: `1px solid ${color}55` }}
    >
      {severity}
    </span>
  );
}

/** Risk-band pill (high/elevated/low). */
export function RiskBadge({ band }: { band: RiskBand }) {
  const color = riskColor(band);
  return (
    <span
      className="inline-flex items-center rounded px-2 py-0.5 text-[11px] font-semibold uppercase tracking-wide"
      style={{ color, background: `${color}22`, border: `1px solid ${color}55` }}
    >
      {band} risk
    </span>
  );
}

/** A circular suspicion gauge 0..100 — gradient arc + glow. */
export function RiskGauge({ score, band }: { score: number; band: RiskBand }) {
  const color = riskColor(band);
  const color2 = band === "high" ? "#fb7185" : band === "elevated" ? "#fbbf24" : "#34d399";
  const pct = Math.max(0, Math.min(100, score));
  return (
    <div className="flex flex-col items-center">
      <div
        className="relative flex h-32 w-32 items-center justify-center rounded-full transition-transform duration-300 hover:scale-105"
        style={{
          background: `conic-gradient(from 180deg, ${color}, ${color2} ${pct * 3.6}deg, var(--color-surface-2) ${pct * 3.6}deg)`,
          boxShadow: `0 0 28px -6px ${color}80`,
        }}
      >
        <div className="pf-glass flex h-24 w-24 flex-col items-center justify-center rounded-full border border-border bg-surface-2">
          <span className="bg-gradient-to-b from-text to-text-dim bg-clip-text text-3xl font-bold text-transparent">{Math.round(score)}</span>
          <span className="text-[10px] uppercase tracking-wider text-muted">/ 100</span>
        </div>
      </div>
      <div className="mt-3"><RiskBadge band={band} /></div>
    </div>
  );
}

/** Empty/loading/error state wrapper — animated pulse for loading. */
export function State({ status, children }: { status: "loading" | "error" | "empty"; children?: ReactNode }) {
  const text = { loading: "Loading…", error: "Failed to load", empty: "Nothing here yet" }[status];
  return (
    <div className="pf-glass flex animate-pulse items-center justify-center rounded-2xl border border-dashed border-border bg-surface/40 p-10 text-sm text-muted">
      {children ?? text}
    </div>
  );
}

/** Primary action button — gradient with glow. */
export function Button({
  children, onClick, disabled, variant = "primary", className, title,
}: {
  children: ReactNode; onClick?: () => void; disabled?: boolean;
  variant?: "primary" | "ghost" | "danger"; className?: string; title?: string;
}) {
  const base = "inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-medium transition-all duration-200 disabled:cursor-not-allowed disabled:opacity-40";
  const variants = {
    primary: "bg-gradient-to-r from-accent to-accent-2 text-white shadow-lg shadow-accent/30 hover:shadow-accent/50 hover:-translate-y-0.5 disabled:hover:translate-y-0",
    ghost: "border border-border bg-surface text-text hover:border-accent hover:text-accent",
    danger: "bg-gradient-to-r from-risk-high to-[#f43f5e] text-white shadow-lg shadow-risk-high/30 hover:-translate-y-0.5",
  };
  return (
    <button onClick={onClick} disabled={disabled} title={title} className={clsx(base, variants[variant], className)}>
      {children}
    </button>
  );
}

/** Page hero header — accent bar, title + description. */
export function PageHero({ title, description, accent }: { title: string; description?: string; accent?: string }) {
  return (
    <div className="mb-5">
      <div className="flex items-center gap-2">
        {accent && <span className="h-5 w-1 rounded-full" style={{ background: accent }} />}
        <h1 className="text-xl font-semibold tracking-tight text-text">{title}</h1>
      </div>
      {description && <p className="mt-1.5 text-xs text-muted">{description}</p>}
    </div>
  );
}
