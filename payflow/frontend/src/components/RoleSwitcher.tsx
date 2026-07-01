/**
 * Role switcher — the demoable RBAC control. Picking a role re-gates the whole
 * console (which tabs are visible, which actions are enabled). Glossy chip
 * styling + a live summary so judges see what changed.
 */

import { useRoleStore } from "../store/role";
import { ROLE_POLICIES } from "../lib/rbac";

export function RoleSwitcher() {
  const { roleKey, setRoleKey, role } = useRoleStore();
  return (
    <div className="flex flex-col gap-1.5">
      <label className="text-[10px] font-semibold uppercase tracking-wider text-muted">
        Acting as role
      </label>
      <div className="pf-sheen relative">
        <select
          value={roleKey}
          onChange={(e) => setRoleKey(e.target.value)}
          className="pf-chip w-full cursor-pointer appearance-none rounded-xl px-3 py-2 pr-8 text-sm font-medium text-text outline-none transition-transform hover:-translate-y-0.5 focus:pf-ring"
          title="Switch the active role — tabs and actions re-gate instantly."
        >
          {ROLE_POLICIES.map((r) => (
            <option key={r.key} value={r.key} className="bg-surface-2 text-text">
              {r.label}
            </option>
          ))}
        </select>
        {/* Custom chevron since appearance-none hides the native one */}
        <span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-accent">▾</span>
      </div>
      <p className="flex items-center gap-1.5 text-[11px] leading-snug text-muted">
        <span className="h-1.5 w-1.5 rounded-full bg-accent shadow-[0_0_6px_var(--color-accent)]" />
        {role().summary}
      </p>
    </div>
  );
}
