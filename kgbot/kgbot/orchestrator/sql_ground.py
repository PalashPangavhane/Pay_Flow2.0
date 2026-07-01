"""Deterministic, schema-grounded SQL column corrector.

Fixes the column-name ANCHORING gap: the model sees `budget_total` in the schema
but still writes `budget` (a natural-sounding guess), the query dies with
"column ... does not exist", and re-prompting with the bare error makes it guess
again. This validates each table-qualified column reference against the DB's own
live `column_catalog` (auto-derived per DB — nothing hardcoded, any new DB benefits
the instant it's serveable) and does two things:

  * AUTO-REWRITE an UNAMBIGUOUS near-miss in place (`actuals` -> `actual_total`),
    deterministically (no LLM) — stable run-to-run, kills the dominant failure
    class before it hits the DB.
  * For AMBIGUOUS / unknown refs (e.g. `budget` when the table has budget_total,
    annual_budget, budget_april…), it does NOT guess — it returns the real column
    MENU so the repair re-prompt is grounded.

Conservative by construction: only table-QUALIFIED columns on REAL tables are
checked (never SELECT-output aliases or CTE names), and a rewrite happens only on
a single dominant match — so it can never corrupt already-valid SQL.
"""
from __future__ import annotations

import difflib

import sqlglot
from sqlglot import exp


def _alias_to_real(tree) -> dict:
    """alias|bare-name (lowercased) -> real table name, from FROM/JOIN tables."""
    m: dict = {}
    for t in tree.find_all(exp.Table):
        real = t.name or ""
        if not real:
            continue
        m[real.lower()] = real
        if t.alias:
            m[t.alias.lower()] = real
    return m


def ground_sql(sql: str, catalog: dict, *, cutoff: float = 0.86, margin: float = 0.08):
    """Return (corrected_sql, invalids).

    corrected_sql: `sql` with unambiguous near-miss columns rewritten (== sql if none).
    invalids: [(real_table, bad_col, [real_cols])] for table-qualified columns that
    don't exist and have NO single dominant match — for a grounded repair hint.
    """
    if not sql or not catalog:
        return sql, []
    try:
        tree = sqlglot.parse_one(sql, read="postgres")
    except Exception:
        return sql, []
    if tree is None:
        return sql, []

    amap = _alias_to_real(tree)
    # real columns per real table, lowercased-key -> original-case value
    realcols: dict = {}
    for real in set(amap.values()):
        cols = catalog.get(real) or catalog.get(real.lower()) or []
        realcols[real.lower()] = {c.lower(): c for c in cols}

    invalids: list = []
    fixes: list = []        # (Column node, corrected name) — mutated in place
    seen_invalid = set()
    for col in tree.find_all(exp.Column):
        tq = (col.table or "").lower()
        if not tq:                       # unqualified → can't safely resolve the table
            continue
        real = amap.get(tq)
        if not real:
            continue
        rc = realcols.get(real.lower(), {})
        if not rc:
            continue
        cname = col.name or ""
        if cname.lower() in rc:          # already valid
            continue
        # invalid column on a real table — single dominant near-miss?
        cands = difflib.get_close_matches(cname.lower(), list(rc.keys()), n=3, cutoff=0.6)
        ranked = sorted(
            ((c, difflib.SequenceMatcher(None, cname.lower(), c).ratio()) for c in cands),
            key=lambda x: -x[1])
        if ranked and ranked[0][1] >= cutoff and (len(ranked) == 1 or ranked[0][1] - ranked[1][1] >= margin):
            fixes.append((col, rc[ranked[0][0]]))
        else:
            key = (real.lower(), cname.lower())
            if key not in seen_invalid:
                seen_invalid.add(key)
                invalids.append((real, cname, sorted(rc.values())))

    if not fixes:
        return sql, invalids
    try:
        for node, newname in fixes:      # mutate the real tree's nodes in place
            node.set("this", exp.to_identifier(newname))
        out = tree.sql(dialect="postgres")
    except Exception:
        return sql, invalids
    return out, invalids


def grounded_hint(invalids: list, *, max_tables: int = 2, max_cols: int = 24) -> str:
    """A grounded repair hint from ground_sql's `invalids`: the EXACT column menu,
    so the model picks a real column instead of guessing another plausible name."""
    if not invalids:
        return ""
    parts = []
    for real, bad, cols in invalids[:max_tables]:
        shown = ", ".join(cols[:max_cols]) + ("…" if len(cols) > max_cols else "")
        parts.append(f"`{bad}` is NOT a column of {real}. Its real columns are: {shown}")
    return ("GROUNDED SCHEMA — use an EXACT column name from the menu (do not invent or "
            "shorten): " + " | ".join(parts))
