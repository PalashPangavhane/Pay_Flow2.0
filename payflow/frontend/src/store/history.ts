/**
 * Usage-history store — logs the analyst's activity (tab visits, GraphRAG
 * questions, FIU case opens + report chats) so the History tab can show a
 * running list. Persisted to localStorage so it survives reloads.
 */

import { create } from "zustand";
import { persist } from "zustand/middleware";

export type HistoryKind = "nav" | "ask" | "investigation" | "chat" | "report";

export interface HistoryEntry {
  id: string;
  ts: number;
  kind: HistoryKind;
  text: string;
}

interface HistoryState {
  entries: HistoryEntry[];
  log: (kind: HistoryKind, text: string) => void;
  clear: () => void;
}

export const useHistoryStore = create<HistoryState>()(
  persist(
    (set) => ({
      entries: [],
      log: (kind, text) =>
        set((s) => {
          // de-dupe an identical consecutive entry (e.g. re-clicking the same tab)
          if (s.entries[0] && s.entries[0].kind === kind && s.entries[0].text === text) return s;
          const entry: HistoryEntry = {
            id: Math.random().toString(36).slice(2),
            ts: Date.now(),
            kind,
            text,
          };
          return { entries: [entry, ...s.entries].slice(0, 300) };
        }),
      clear: () => set({ entries: [] }),
    }),
    { name: "payflow-history" },
  ),
);

/** Fire-and-forget logger usable outside React components. */
export function logHistory(kind: HistoryKind, text: string) {
  useHistoryStore.getState().log(kind, text);
}
