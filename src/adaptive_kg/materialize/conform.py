"""Conform multi-grain dimension entities — Tier 2 of the entity-conformance fix.

Some dimension entities are at a FINER grain than "one real-world thing": e.g.
`entity_employer` holds one row per employer *engagement* (sector / placement-group
/ year), and the same company appears under many ids AND many spelling variants
("Quess Corp Limited", "Quess Corp", "Quess Corp Ltd", "Quess Corp Limited (IKEA)").
Grouping by id or even exact name scatters the company across dozens of buckets, so
"top employers" is wrong.

This ADDS (never removes — the fine grain stays) a `<name>_canonical` column to each
detected multi-grain text-name dimension, populated with a normalized company key, so
a chatbot can `GROUP BY <name>_canonical` for a true company-level rollup. Data-
agnostic: detection is from the data's own cardinality; canonicalization is generic
legal-suffix / parenthetical normalization (nothing domain-specific hardcoded).

Idempotent and additive — safe to re-run after each materialize.
"""
from __future__ import annotations

import re

import psycopg

from adaptive_kg.review.code_glossary import _entity_tables, _q

# Generic corporate legal-entity suffixes dropped when forming the canonical key.
# International, not domain-specific. `corp`/`co` are KEPT (often part of the brand,
# and keeping them still collapses the "<brand> Corp [Ltd|Limited|Pvt]" variants).
_LEGAL_SUFFIXES = {
    "limited", "ltd", "pvt", "private", "llp", "llc", "inc", "incorporated",
    "corporation", "plc", "gmbh", "pte", "sa", "srl", "bv", "ag", "nv", "oy",
}


def canonical_name(raw: str) -> str:
    """Generic company-name canonical key: lowercase, drop parenthetical tags
    ('(IKEA)'), strip punctuation, drop legal suffixes. '' for empty/None."""
    if not raw:
        return ""
    s = raw.lower()
    s = re.sub(r"\([^)]*\)", " ", s)        # drop "(End Client)" tags
    s = re.sub(r"[^a-z0-9 ]+", " ", s)       # punctuation -> space
    toks = [t for t in s.split() if t and t not in _LEGAL_SUFFIXES]
    return " ".join(toks).strip()


def _name_column(conn, schema: str, table: str) -> str | None:
    """The entity's display-name column: prefer a column literally named `name`,
    else `label_t1` (the materializer's display label). None if neither is text."""
    cols = {r[0]: r[1] for r in conn.execute(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_schema=%s AND table_name=%s", (schema, table)).fetchall()}
    for cand in ("name", "label_t1", "label_t2"):
        if cand in cols and "char" in cols[cand] or cols.get(cand) == "text":
            return cand
    return None


def detect_multigrain(conn, schema: str, ont, *, min_ratio: float = 1.15,
                      min_rows: int = 200, max_rows: int = 250_000) -> list[dict]:
    """Dimension entities whose rows-per-distinct-name exceeds `min_ratio` (the same
    name recurs across many rows) — candidates for a canonical rollup key. FACT tables
    (huge — millions of rows) are skipped via a fast reltuples estimate, both because a
    dimension isn't that large and because COUNT(DISTINCT) on a fact is needlessly slow."""
    est = {r[0]: int(r[1]) for r in conn.execute(
        "SELECT relname, GREATEST(reltuples, 0) FROM pg_class c JOIN pg_namespace n "
        "ON c.relnamespace = n.oid WHERE n.nspname = %s AND relname LIKE 'entity_%%'",
        (schema,)).fetchall()}
    out: list[dict] = []
    for tbl in _entity_tables(ont):
        if est.get(tbl, 0) > max_rows:        # skip fact tables — not dimensions
            continue
        name_col = _name_column(conn, schema, tbl)
        if not name_col:
            continue
        try:
            rows, names = conn.execute(
                f"SELECT count(*), count(DISTINCT {_q(name_col)}) FROM {_q(schema)}.{_q(tbl)}"
            ).fetchone()
        except Exception:
            continue
        if rows >= min_rows and names and rows / names >= min_ratio:
            out.append({"table": tbl, "name_col": name_col, "rows": rows,
                        "distinct_names": names, "ratio": round(rows / names, 2)})
    return out


def _conform_table(conn, schema: str, tbl: str, name_col: str, *,
                   min_reduction: float = 0.02) -> dict:
    """Add `<name_col>_canonical` and populate it. Skips (drops the column) when
    canonicalization doesn't actually merge variants (distinct barely shrinks) — so
    a dimension of genuinely-unique names (people) never gets a useless column."""
    canon_col = f"{name_col}_canonical"
    names = [r[0] for r in conn.execute(
        f"SELECT DISTINCT {_q(name_col)} FROM {_q(schema)}.{_q(tbl)} "
        f"WHERE {_q(name_col)} IS NOT NULL").fetchall()]
    mapping = {n: canonical_name(n) for n in names}
    distinct_canon = len({v for v in mapping.values() if v})
    reduction = 1 - (distinct_canon / len(names)) if names else 0.0
    if reduction < min_reduction:
        return {"table": tbl, "skipped": True, "reason": "no meaningful merge",
                "distinct_names": len(names), "distinct_canonical": distinct_canon}

    conn.execute(f"ALTER TABLE {_q(schema)}.{_q(tbl)} "
                 f"ADD COLUMN IF NOT EXISTS {_q(canon_col)} text")
    # Push the name->canonical map through a temp table, then one set-based UPDATE.
    conn.execute("CREATE TEMP TABLE _cmap (n text, c text) ON COMMIT DROP")
    with conn.cursor().copy("COPY _cmap (n, c) FROM STDIN") as cp:
        for n, c in mapping.items():
            cp.write_row((n, c))
    conn.execute(f"UPDATE {_q(schema)}.{_q(tbl)} t SET {_q(canon_col)} = m.c "
                 f"FROM _cmap m WHERE t.{_q(name_col)} = m.n")
    return {"table": tbl, "skipped": False, "canonical_col": canon_col,
            "distinct_names": len(names), "distinct_canonical": distinct_canon,
            "merged": len(names) - distinct_canon}


def conform_db(dsn: str, schema: str, ont, dbname: str | None = None) -> list[dict]:
    """Detect multi-grain dimensions and add their canonical key. Returns a per-
    table report. Each table commits independently so one failure can't undo others."""
    report: list[dict] = []
    kw = {"dbname": dbname} if dbname else {}
    with psycopg.connect(dsn, connect_timeout=10, **kw) as conn:
        conn.autocommit = False
        cands = detect_multigrain(conn, schema, ont)
        for c in cands:
            try:
                report.append(_conform_table(conn, schema, c["table"], c["name_col"]))
                conn.commit()
            except Exception as e:
                conn.rollback()
                report.append({"table": c["table"], "skipped": True, "reason": str(e)[:120]})
    return report
