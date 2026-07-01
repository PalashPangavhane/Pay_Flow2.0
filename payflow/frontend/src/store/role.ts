/**
 * Role store — the active role, persisted to localStorage and sent as the
 * X-Payflow-Role header on every API call. This is the single source of truth
 * for RBAC on the client; switching it re-gates the whole UI (tabs + actions).
 */

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { DEFAULT_ROLE, roleByKey } from "../lib/rbac";
import type { RolePolicy } from "../lib/types";

interface RoleState {
  roleKey: string;
  setRoleKey: (key: string) => void;
  role: () => RolePolicy;   // resolved policy (recomputed on read)
}

export const useRoleStore = create<RoleState>()(
  persist(
    (set, get) => ({
      roleKey: DEFAULT_ROLE,
      setRoleKey: (key) => set({ roleKey: key }),
      role: () => roleByKey(get().roleKey),
    }),
    { name: "payflow.role" },   // localStorage key
  ),
);
