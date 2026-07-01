/**
 * Theme store — light/dark toggle, persisted. The CSS reads the `data-theme`
 * attribute on <html> (set via the effect) to swap palettes, so the whole app
 * re-themes with no re-render churn.
 */

import { create } from "zustand";
import { persist } from "zustand/middleware";

export type ThemeMode = "dark" | "light";

interface ThemeState {
  mode: ThemeMode;
  setMode: (m: ThemeMode) => void;
  toggle: () => void;
}

export const useThemeStore = create<ThemeState>()(
  persist(
    (set, get) => ({
      mode: "dark",
      setMode: (mode) => set({ mode }),
      toggle: () => set({ mode: get().mode === "dark" ? "light" : "dark" }),
    }),
    { name: "payflow.theme" },
  ),
);
