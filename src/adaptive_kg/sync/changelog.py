"""Append-only KG changelog — a human-readable record of every incremental change
applied to a materialized KG (appends, edits, schema drift, card samples), each stamped
with the time it happened.

Lives at  ontologies/<db>/CHANGELOG.md  next to the db's other artifacts, so the audit
trail travels with the KG. Machine-readable mirror at  ontologies/<db>/changelog.jsonl
(one JSON object per change) for tooling.

Data-agnostic: any db / table / operation. Wired into the incremental apply paths so the
log is written as a side-effect of actually changing the KG (never hand-maintained).
"""
from __future__ import annotations

import datetime
import json
import os

_BASE = "/workspace/adaptive-kg/ontologies"


def _now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def record(db: str, op: str, summary: str, *, details: list[str] | None = None,
           rows: int | None = None, source: str | None = None, ts: str | None = None) -> str:
    """Append one change. `op` is a short verb (append / edit / schema / card-sample /
    materialize). `summary` is a one-liner; `details` are per-table bullets."""
    ts = ts or _now()
    root = f"{_BASE}/{db}"
    os.makedirs(root, exist_ok=True)
    md = f"{root}/CHANGELOG.md"

    if not os.path.exists(md):
        with open(md, "w") as f:
            f.write(f"# Changelog — `{db}` knowledge graph\n\n"
                    f"Incremental changes applied to the materialized KG, newest at the "
                    f"bottom. Written automatically by the sync/apply pipeline.\n")
    with open(md, "a") as f:
        head = f"\n## {ts} · {op}"
        if rows is not None:
            head += f" · {rows:+,} rows"
        f.write(head + "\n")
        if source:
            f.write(f"*source: {source}*\n\n")
        f.write(summary.rstrip() + "\n")
        for d in (details or []):
            f.write(f"- {d}\n")

    with open(f"{root}/changelog.jsonl", "a") as f:
        f.write(json.dumps({"ts": ts, "op": op, "summary": summary, "rows": rows,
                            "source": source, "details": details or []}) + "\n")
    return md
