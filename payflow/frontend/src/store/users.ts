/**
 * Onboarded-users store — the User Onboarding tab creates users with a role and
 * per-database access rules (which DBs, table/column restrictions, row filters).
 * Persisted to localStorage so the demo list survives reloads.
 */

import { create } from "zustand";
import { persist } from "zustand/middleware";

export interface DbAccess {
  db: string;
  restrict: string; // tables/columns this user is restricted to (free text)
  filter: string;   // row-level filter, e.g. "extended_bva_v5.Region = SR"
}

export interface OnboardedUser {
  id: string;
  name: string;
  email: string;
  mobile: string;
  role: string;
  dbAccess: DbAccess[];
  createdAt: number;
}

interface UsersState {
  users: OnboardedUser[];
  addUser: (u: Omit<OnboardedUser, "id" | "createdAt">) => void;
  removeUser: (id: string) => void;
}

export const useUsersStore = create<UsersState>()(
  persist(
    (set) => ({
      users: [],
      addUser: (u) =>
        set((s) => ({
          users: [
            { ...u, id: Math.random().toString(36).slice(2), createdAt: Date.now() },
            ...s.users,
          ],
        })),
      removeUser: (id) => set((s) => ({ users: s.users.filter((x) => x.id !== id) })),
    }),
    { name: "payflow-users" },
  ),
);
