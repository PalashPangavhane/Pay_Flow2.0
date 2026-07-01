"""Deterministic SQL guard — parser-based (sqlglot), not regex.

A regex guard is bypassable (SELECT *, alias/chr laundering, UNION to system
catalogs, 'limit' tokens in strings). This version parses the SQL into an AST
and enforces structurally:
  * exactly one read-only SELECT (no DDL/DML nodes anywhere)
  * no `SELECT *` / `tbl.*` projections (so the banned-column check can't be evaded)
  * banned PII columns rejected by AST column reference (projection, WHERE, etc.)
  * no system schemas / pg_* tables; optional schema allow-list
  * anonymous/dangerous functions blocked (chr, pg_*, lo_*, xml, dblink, ...)
  * a real top-level LIMIT enforced structurally
  * structural detection of single-scalar aggregates (for k-anon downstream)

This is the action channel. It is still backed by inbound result filtering in
the gateway and (when the real DB lands) a least-privilege Postgres role.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

_FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
    exp.TruncateTable, exp.Merge, exp.Command, exp.Set, exp.Use, exp.Grant,
)
_SYSTEM_SCHEMAS = {"pg_catalog", "information_schema", "pg_temp", "pg_toast"}
_DANGEROUS_FUNC_NAMES = {
    "chr", "ascii", "encode", "decode", "convert_from", "convert_to",
    "query_to_xml", "xmltable", "xpath", "dblink", "copy", "lo_import",
    "lo_export", "pg_sleep", "current_setting", "set_config", "version",
    "current_user", "session_user", "inet_server_addr",
    # server/db metadata leaks (sqlglot maps some of these to typed nodes
    # whose sql_name() differs, so list both spellings):
    "current_version", "current_database", "current_catalog", "current_schema",
    "current_schemas", "current_role", "txid_current", "inet_client_addr",
    "pg_backend_pid", "pg_postmaster_start_time",
}


@dataclass
class GuardResult:
    ok: bool
    sql: str = ""
    reason: str = ""
    blocked: list = field(default_factory=list)
    is_aggregate: bool = False        # scalar OR grouped aggregate (k-anon exempt)


def _is_scalar_aggregate(select: exp.Select) -> bool:
    """True if every projection is an aggregate and there is no GROUP BY
    (a single-row scalar result, e.g. SELECT count(*) FROM t)."""
    if select.args.get("group"):
        return False
    exprs = select.expressions
    if not exprs:
        return False
    for e in exprs:
        inner = e.unalias() if isinstance(e, exp.Alias) else e
        if not list(inner.find_all(exp.AggFunc)):
            return False
    return True


def _is_distinct_projection(select: exp.Select) -> bool:
    """True for `SELECT DISTINCT col[, ...] FROM ...` (no aggregates needed).

    A DISTINCT projection collapses duplicate rows into distinct VALUE groups —
    it is semantically identical to `SELECT col ... GROUP BY col`, which is
    already k-anon-exempt below. Treating them differently was an inconsistency:
    a funder-name lookup `SELECT DISTINCT funder_name WHERE … ILIKE '%silicon%'`
    got refused for "below k" while the equivalent GROUP BY would have run. This
    adds NO exposure the GROUP BY path doesn't already allow — enumerating a
    person-identifying column is stopped by the banned-column guard (PII columns
    are banned at low tiers), not by k-anon."""
    return select.args.get("distinct") is not None


def _arg(node, *keys):
    """Version-safe arg lookup: sqlglot suffixes Python-keyword args
    ('from'->'from_', 'with'->'with_'); accept either spelling."""
    for k in keys:
        v = node.args.get(k)
        if v is not None:
            return v
    return None


def _cte_map(root) -> dict:
    """{cte_name: its SELECT} from the WITH clause of `root`, for aggregate look-through."""
    out: dict = {}
    w = _arg(root, "with", "with_")
    if w:
        for cte in w.expressions:
            nm = (cte.alias or "").lower()
            if nm and isinstance(cte.this, exp.Select):
                out[nm] = cte.this
    return out


def _is_aggregate(select: exp.Select, cte_map: dict | None = None) -> bool:
    """True for any query whose rows are GROUPS, not individuals — scalar
    (count(*)), grouped (… GROUP BY label), a DISTINCT value-enumeration, OR a
    pass-through over an aggregate CTE/sub-query (e.g. `WITH g AS (… GROUP BY …)
    SELECT … FROM g ORDER BY … LIMIT 3`). The text-to-SQL pipeline emits the
    CTE/sub-query shape for top-N questions; without look-through it was wrongly
    treated as individual rows and refused by k-anon, while the flat GROUP BY the
    agent emits passed. Safe: an outer JOIN (which could re-introduce individuals)
    or a non-aggregate source returns False; exposing an identifier is still
    stopped by the banned-column guard."""
    if (bool(select.args.get("group"))
            or _is_scalar_aggregate(select)
            or _is_distinct_projection(select)):
        return True
    if select.args.get("joins"):           # an outer join could re-introduce individuals
        return False
    frm = _arg(select, "from", "from_")
    if frm is None:
        return False
    src = frm.this
    cte_map = cte_map or {}
    if isinstance(src, exp.Subquery) and isinstance(src.this, exp.Select):
        return _is_aggregate(src.this, cte_map)
    if isinstance(src, exp.Table):
        inner = cte_map.get((src.name or "").lower())
        return inner is not None and _is_aggregate(inner, cte_map)
    return False


def _func_name(fn: exp.Func) -> str:
    try:
        return (fn.sql_name() or "").lower()
    except Exception:
        return (getattr(fn, "name", "") or "").lower()


def _alias_table_map(tree) -> dict:
    """Map every table ALIAS and bare table name in the query to its real table
    name (lowercased), so a column reference like `cen.name` can be resolved to
    `entity_center.name` for the table-qualified ban check."""
    m: dict = {}
    for tbl in tree.find_all(exp.Table):
        real = (tbl.name or "").lower()
        if not real:
            continue
        m[real] = real
        alias = (tbl.alias or "").lower()
        if alias:
            m[alias] = real
    return m


def guard(sql: str, *, allowed_schema: str = "", banned_columns=(), banned_qualified=(),
          disabled_tables=(), row_limit: int = 1000) -> GuardResult:
    raw = (sql or "").strip().rstrip(";").strip()
    if not raw:
        return GuardResult(False, reason="empty query")

    try:
        stmts = [s for s in sqlglot.parse(raw, read="postgres") if s is not None]
    except Exception:
        return GuardResult(False, reason="could not parse SQL")
    if len(stmts) != 1:
        return GuardResult(False, reason="exactly one statement is allowed")
    tree = stmts[0]

    # DDL/DML anywhere (root or nested) -> reject
    if isinstance(tree, _FORBIDDEN_NODES):
        return GuardResult(False, reason=f"forbidden statement: {type(tree).__name__}")
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            return GuardResult(False, reason=f"forbidden statement: {type(node).__name__}")

    selects = list(tree.find_all(exp.Select))
    if not selects:
        return GuardResult(False, reason="only read-only SELECT queries are allowed")

    # no star projections (count(*) is fine — that Star is inside a Func)
    for sel in selects:
        for e in sel.expressions:
            if isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)):
                return GuardResult(False, reason="SELECT * is not allowed — list explicit columns")

    # tables: no system schemas / pg_* tables; optional schema allow-list
    for tbl in tree.find_all(exp.Table):
        sch = (tbl.db or "").lower()
        name = (tbl.name or "").lower()
        if sch in _SYSTEM_SCHEMAS or name.startswith("pg_"):
            return GuardResult(False, reason=f"access to system catalog '{name or sch}' is not allowed")
        if allowed_schema and sch and sch != allowed_schema.lower():
            return GuardResult(False, reason=f"schema '{sch}' not allowed (only {allowed_schema})")

    # Layer 1b: admin-disabled tables — the same AST table walk catches a disabled
    # table anywhere (FROM / JOIN / subquery / CTE), even if the model hallucinated
    # its name. Deterministic; no regex, no model.
    disabled_lower = {str(t).lower() for t in disabled_tables}
    if disabled_lower:
        hit = sorted({(tbl.name or "").lower() for tbl in tree.find_all(exp.Table)
                      if (tbl.name or "").lower() in disabled_lower})
        if hit:
            return GuardResult(False, reason=f"table(s) disabled: {', '.join(hit)}", blocked=hit)

    # dangerous / unknown functions
    for fn in tree.find_all(exp.Func):
        nm = _func_name(fn)
        if nm in _DANGEROUS_FUNC_NAMES or nm.startswith(("pg_", "lo_")):
            return GuardResult(False, reason=f"function '{nm}' is not allowed")
    for anon in tree.find_all(exp.Anonymous):
        nm = (anon.name or "").lower()
        if nm in _DANGEROUS_FUNC_NAMES or nm.startswith(("pg_", "lo_")):
            return GuardResult(False, reason=f"function '{nm}' is not allowed")

    # banned PII columns by AST reference (covers projection, WHERE, alias source).
    # Two kinds: BARE bans (`aadhaar`) hit on every table; TABLE-QUALIFIED bans
    # (`entity_person.name`) hit only on their table — so a PII `name` on persons
    # no longer over-blocks an innocuous `name` on centers.
    banned_lower = {b.lower() for b in banned_columns}
    banned_qual = {q.lower() for q in banned_qualified}
    if banned_lower or banned_qual:
        amap = _alias_table_map(tree)
        real_tables = set(amap.values())
        sole_table = next(iter(real_tables)) if len(real_tables) == 1 else None
        # Column names that are banned on SOME table (for the ambiguous-reference rule).
        qual_cols = {q.rsplit(".", 1)[-1] for q in banned_qual}
        hit = set()
        for col in tree.find_all(exp.Column):
            cn = (col.name or "").lower()
            if cn in banned_lower:                         # PII everywhere
                hit.add(col.name)
                continue
            if not banned_qual or cn not in qual_cols:
                continue
            ctab = (col.table or "").lower()
            real = amap.get(ctab) if ctab else sole_table
            if real is not None:
                if f"{real}.{cn}" in banned_qual:          # resolved to a banned table
                    hit.add(f"{real}.{col.name}")
            else:
                # Unqualified reference in a multi-table query: we can't prove which
                # table it came from, so fail safe and block (rare — the model
                # qualifies columns in joins; single-table queries resolve exactly).
                hit.add(col.name)
        if hit:
            return GuardResult(False, reason="query references banned PII column(s)", blocked=sorted(hit))

    scalar_agg = _is_scalar_aggregate(selects[0]) if isinstance(tree, exp.Select) else False
    aggregate = _is_aggregate(selects[0], _cte_map(tree)) if isinstance(tree, exp.Select) else False

    # enforce a real top-level LIMIT (skip pure scalar aggregates)
    out_tree = tree
    if not scalar_agg and not tree.args.get("limit"):
        try:
            out_tree = tree.limit(row_limit)
        except Exception:
            return GuardResult(False, reason="could not apply row limit")

    return GuardResult(True, sql=out_tree.sql(dialect="postgres"), is_aggregate=aggregate)
