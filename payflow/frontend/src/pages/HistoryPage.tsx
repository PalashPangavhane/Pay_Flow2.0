/**
 * History — a running list of the analyst's activity this session (tab visits,
 * GraphRAG questions, FIU case opens + report chats), newest first.
 */

import { State } from "../components/Primitives";
import { useHistoryStore, type HistoryKind } from "../store/history";

const KIND_LABEL: Record<HistoryKind, string> = {
  nav: "opened",
  ask: "graphrag",
  investigation: "investigation",
  chat: "report chat",
  report: "fiu report",
};

function fmtTime(ts: number): string {
  const d = new Date(ts);
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function HistoryPage() {
  const entries = useHistoryStore((s) => s.entries);
  const clear = useHistoryStore((s) => s.clear);

  return (
    <div className="mx-auto max-w-3xl space-y-4">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-lg font-semibold">History</h1>
          <p className="text-xs text-muted">Your recent activity in PayFlow, newest first.</p>
        </div>
        {entries.length > 0 && (
          <button
            type="button"
            onClick={clear}
            className="rounded-lg border border-border px-3 py-1.5 text-xs text-muted hover:border-accent hover:text-text"
          >
            Clear history
          </button>
        )}
      </div>

      {entries.length === 0 ? (
        <State status="empty">No activity yet — navigate around and it will show up here.</State>
      ) : (
        <div className="divide-y divide-border overflow-hidden rounded-xl border border-border">
          {entries.map((e) => (
            <div key={e.id} className="flex items-center gap-3 px-4 py-2.5 hover:bg-surface-2">
              <span className="w-24 shrink-0 rounded-full bg-accent/15 px-2 py-0.5 text-center text-[10px] uppercase tracking-wide text-accent">
                {KIND_LABEL[e.kind] ?? e.kind}
              </span>
              <span className="flex-1 truncate text-sm text-text">{e.text}</span>
              <span className="shrink-0 text-[11px] text-muted">{fmtTime(e.ts)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
