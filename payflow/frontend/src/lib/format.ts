/**
 * Formatting helpers — keep numbers consistent and legible across the UI.
 * The previous PayFlow was "messy and random numbers"; these enforce a clean,
 * precise presentation (currency, percents, compact counts).
 */

const INR = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });

export function rupees(n: number): string {
  return `₹${INR.format(Math.round(n))}`;
}

export function compact(n: number): string {
  return new Intl.NumberFormat("en-IN", { notation: "compact", maximumFractionDigits: 1 }).format(n);
}

export function percent(n: number, digits = 1): string {
  return `${(n * 100).toFixed(digits)}%`;
}

export function riskColor(band: "low" | "elevated" | "high"): string {
  return { low: "var(--color-risk-low)", elevated: "var(--color-risk-elevated)", high: "var(--color-risk-high)" }[band];
}

export function severityColor(sev: "low" | "medium" | "high"): string {
  return { low: "var(--color-risk-low)", medium: "var(--color-risk-elevated)", high: "var(--color-risk-high)" }[sev];
}
