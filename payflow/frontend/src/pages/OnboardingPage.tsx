/**
 * User Onboarding — create a user, assign an RBAC role, and set role-based
 * access control per database (which DBs, table/column restrictions, row
 * filters). Users persist locally so the list survives reloads.
 */

import { useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { Api } from "../lib/api";
import { Panel } from "../components/Primitives";
import { ROLE_POLICIES, ALL_TABS } from "../lib/rbac";
import { useUsersStore, type DbAccess } from "../store/users";
import { logHistory } from "../store/history";

const ROLES = [
  { key: "superadmin", label: "Superadmin", tabs: ALL_TABS as string[], permissions: ["*  full access"] },
  ...ROLE_POLICIES.map((r) => ({
    key: r.key,
    label: r.label,
    tabs: r.tabs as string[],
    permissions: r.permissions,
  })),
];

const inputCls =
  "w-full rounded-lg border border-border bg-surface px-3 py-2 text-sm text-text outline-none focus:border-accent";

export function OnboardingPage() {
  const users = useUsersStore((s) => s.users);
  const addUser = useUsersStore((s) => s.addUser);
  const removeUser = useUsersStore((s) => s.removeUser);

  const { data: kgData } = useQuery({ queryKey: ["connected-kgs"], queryFn: Api.connectedKgs });
  const dbOptions = [...(kgData?.kgs ?? []).map((k) => k.name), "Synthetic (PayFlow)"];
  const firstDb = dbOptions[0] ?? "";

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [mobile, setMobile] = useState("");
  const [role, setRole] = useState("fraud_analyst");
  const [password, setPassword] = useState("");
  const [rows, setRows] = useState<DbAccess[]>([{ db: firstDb, restrict: "", filter: "" }]);
  const [saved, setSaved] = useState(false);

  const selectedRole = ROLES.find((r) => r.key === role) ?? ROLES[0];
  const canSave = !!(name.trim() && email.trim() && mobile.trim());

  const setRow = (i: number, patch: Partial<DbAccess>) =>
    setRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  const addRow = () => setRows((rs) => [...rs, { db: firstDb, restrict: "", filter: "" }]);
  const removeRow = (i: number) => setRows((rs) => rs.filter((_, j) => j !== i));

  const submit = () => {
    if (!canSave) return;
    addUser({
      name: name.trim(),
      email: email.trim(),
      mobile: mobile.trim(),
      role,
      dbAccess: rows.filter((r) => r.db),
    });
    logHistory("nav", `Onboarded user ${name.trim()} (${selectedRole.label})`);
    setName("");
    setEmail("");
    setMobile("");
    setPassword("");
    setRows([{ db: firstDb, restrict: "", filter: "" }]);
    setSaved(true);
    setTimeout(() => setSaved(false), 2500);
  };

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-lg font-semibold">User onboarding</h1>
        <p className="text-xs text-muted">Add a user, assign an RBAC role, and set role-based access control per database.</p>
      </div>

      <Panel title="User form" subtitle="Add or edit user details and permissions">
        {/* identity */}
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <Field label="Name" required>
            <input className={inputCls} value={name} onChange={(e) => setName(e.target.value)} placeholder="dev_dipak" />
          </Field>
          <Field label="Email" required>
            <input className={inputCls} value={email} onChange={(e) => setEmail(e.target.value)} placeholder="user@unionbank.in" />
          </Field>
          <Field label="Mobile" required>
            <input className={inputCls} value={mobile} onChange={(e) => setMobile(e.target.value)} placeholder="9876543210" />
          </Field>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
          <Field label="Role" required>
            <select className={inputCls} value={role} onChange={(e) => setRole(e.target.value)}>
              {ROLES.map((r) => (
                <option key={r.key} value={r.key} className="bg-surface-2">{r.label}</option>
              ))}
            </select>
          </Field>
          <Field label="Reset password">
            <input type="password" className={inputCls} value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Leave blank to keep existing" />
          </Field>
        </div>

        {/* RBAC role-based action control preview */}
        <div className="mt-4 rounded-xl border border-border bg-surface-2 p-3">
          <div className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-muted">
            RBAC — {selectedRole.label} can access
          </div>
          <div className="mb-2 flex flex-wrap gap-1.5">
            {selectedRole.tabs.map((tb) => (
              <span key={tb} className="rounded-full bg-accent/15 px-2 py-0.5 text-[10px] text-accent">{tb.replace(/-/g, " ")}</span>
            ))}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {selectedRole.permissions.map((p) => (
              <span key={p} className="rounded border border-border bg-surface px-2 py-0.5 text-[10px] text-muted">{p}</span>
            ))}
          </div>
        </div>

        {/* per-database access control */}
        <div className="mt-5">
          <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-muted">Database access control</div>
          <div className="space-y-3">
            {rows.map((r, i) => (
              <div key={i} className="grid grid-cols-1 gap-3 rounded-xl border border-border bg-surface p-3 md:grid-cols-[auto_1fr_1fr_1fr]">
                <div className="flex items-end pb-0.5">
                  <button
                    type="button"
                    onClick={() => (rows.length > 1 ? removeRow(i) : addRow())}
                    className="h-9 w-9 rounded-lg border border-border text-lg leading-none text-muted hover:border-accent hover:text-accent"
                    title={rows.length > 1 ? "remove" : "add"}
                  >
                    {rows.length > 1 ? "−" : "+"}
                  </button>
                </div>
                <Field label="Select database to allow access">
                  <select className={inputCls} value={r.db} onChange={(e) => setRow(i, { db: e.target.value })}>
                    {dbOptions.map((d) => (
                      <option key={d} value={d} className="bg-surface-2">{d}</option>
                    ))}
                  </select>
                </Field>
                <Field label="Restrict table/column">
                  <input className={inputCls} value={r.restrict} onChange={(e) => setRow(i, { restrict: e.target.value })} placeholder="e.g. entity_account.customer_name" />
                </Field>
                <Field label="Set permission (row filter)">
                  <input className={inputCls} value={r.filter} onChange={(e) => setRow(i, { filter: e.target.value })} placeholder="e.g. entity_account.country = IN" />
                </Field>
              </div>
            ))}
          </div>
          <button
            type="button"
            onClick={addRow}
            className="mt-2 rounded-lg border border-dashed border-border px-3 py-1.5 text-xs text-muted hover:border-accent hover:text-accent"
          >
            + add database access
          </button>
        </div>

        <div className="mt-5 flex items-center gap-3">
          <button
            type="button"
            disabled={!canSave}
            onClick={submit}
            className="rounded-lg bg-accent px-5 py-2.5 text-sm font-medium text-white hover:opacity-90 disabled:opacity-50"
          >
            Create user
          </button>
          {saved && <span className="text-xs text-risk-low">✓ user onboarded</span>}
          {!canSave && <span className="text-xs text-muted">Name, email and mobile are required.</span>}
        </div>
      </Panel>

      {/* onboarded users */}
      <Panel title="Onboarded users" subtitle={`${users.length} user${users.length === 1 ? "" : "s"}`}>
        {users.length === 0 ? (
          <p className="text-xs text-muted">No users yet — create one above.</p>
        ) : (
          <div className="divide-y divide-border overflow-hidden rounded-xl border border-border">
            {users.map((u) => {
              const rl = ROLES.find((r) => r.key === u.role);
              return (
                <div key={u.id} className="flex items-center gap-3 px-4 py-2.5 hover:bg-surface-2">
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-accent to-accent-2 text-xs font-bold text-white">
                    {u.name.slice(0, 1).toUpperCase()}
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm font-semibold text-text">
                      {u.name}
                      <span className="ml-2 rounded-full bg-accent/15 px-1.5 py-0.5 text-[10px] text-accent">{rl?.label ?? u.role}</span>
                    </div>
                    <div className="truncate text-[11px] text-muted">
                      {u.email} · {u.mobile} · {u.dbAccess.length} DB{u.dbAccess.length === 1 ? "" : "s"}
                    </div>
                  </div>
                  <button type="button" onClick={() => removeUser(u.id)} className="text-xs text-muted hover:text-risk-high">
                    Remove
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </Panel>
    </div>
  );
}

function Field({ label, required, children }: { label: string; required?: boolean; children: ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1 block text-[10px] font-semibold uppercase tracking-wider text-muted">
        {label}
        {required && <span className="text-risk-high"> *</span>}
      </span>
      {children}
    </label>
  );
}
