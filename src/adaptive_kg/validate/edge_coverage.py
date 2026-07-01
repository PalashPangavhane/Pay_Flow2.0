"""Data-agnostic edge-coverage audit.

A named-but-EMPTY edge ships clean through name-based validation (the name is right),
but every graph traversal over it silently returns nothing — so a graph question gets a
confidently-wrong "none". This audit counts rows in every edge_* table and flags any at
ZERO, making the gap HONEST at build time.

It is observe-only: it does NOT alter, drop, or invent edges. The ingestion pipeline
remains the single source of truth for what edges exist; this only reports which of them
the data actually populated. The threshold is exactly zero — universal, no schema
knowledge, works on any DB.
"""
from __future__ import annotations

import psycopg


def audit_edge_rows(dsn: str, schema: str, *, dbname: str | None = None) -> list[dict]:
    """[{edge, rows, empty}] for every edge_* table in `schema`, ordered empties-first."""
    kw = {"dbname": dbname} if dbname else {}
    out: list[dict] = []
    with psycopg.connect(dsn, autocommit=True, **kw) as pg:
        edges = [r[0] for r in pg.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema=%s "
            "AND table_name LIKE 'edge_%%' ORDER BY 1", (schema,)).fetchall()]
        for et in edges:
            n = pg.execute(f'SELECT count(*) FROM "{schema}"."{et}"').fetchone()[0]
            out.append({"edge": et, "rows": n, "empty": n == 0})
    out.sort(key=lambda a: (not a["empty"], a["edge"]))   # empties first
    return out


def report(audit: list[dict]) -> str:
    """Human-readable summary. Empty edges are the honest gap to surface."""
    empty = [a for a in audit if a["empty"]]
    lines = [f"edge coverage: {len(audit)-len(empty)}/{len(audit)} populated, "
             f"{len(empty)} EMPTY (graph traversal over these returns nothing)"]
    for a in empty:
        lines.append(f"  ✗ {a['edge']}  (0 rows)")
    return "\n".join(lines)


def empties(audit: list[dict]) -> list[str]:
    """Just the names of the zero-row edges — for a manifest/skills hint or a CI gate."""
    return [a["edge"] for a in audit if a["empty"]]
