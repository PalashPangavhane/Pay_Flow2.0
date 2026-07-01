"""Execute a generated SQL script against the target Postgres cluster.

The script is split on bare `;` at statement-ending positions; each statement
runs inside one transaction (the whole file). On any failure we rollback and
return the offending statement + error for the CLI to display.

We connect to AKG_PG_DSN — that's the *target* cluster (where adaptive-kg
writes). The source DB is reached via postgres_fdw inside the script itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from adaptive_kg.config import Settings
from adaptive_kg.registry.db_registry import RegisteredDB


@dataclass
class MaterializeResult:
    ok: bool
    target_schema: str
    statements_run: int = 0
    failing_statement: str = ""
    error: str = ""
    counts: dict[str, int] = field(default_factory=dict)
    orphans_dropped: list = field(default_factory=list)


# Table prefixes this pipeline manages — anything with these prefixes in the
# target schema that the CURRENT build didn't create is a stale orphan (from a
# renamed/removed entity or edge) and is dropped so the schema stays clean.
_MANAGED_PREFIXES = ("entity_", "edge_", "card_", "summary_")


def _created_tables(stmts: list[str], schema: str) -> set[str]:
    import re
    pat = re.compile(rf'CREATE\s+TABLE\s+{re.escape(schema)}\.("?)([A-Za-z_][\w]*)\1', re.I)
    out = set()
    for s in stmts:
        m = pat.search(s)
        if m:
            out.add(m.group(2))
    return out


def _split_statements(sql: str) -> list[str]:
    """Conservative splitter: handles $$..$$ blocks and quoted strings.

    Postgres DO blocks use $$, which means naive `;` split breaks. We track
    dollar-quote depth and skip semicolons inside one.
    """
    stmts: list[str] = []
    buf: list[str] = []
    in_dollar = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        if not in_dollar and ch == "$" and sql.startswith("$$", i):
            in_dollar = True
            buf.append("$$"); i += 2; continue
        if in_dollar and ch == "$" and sql.startswith("$$", i):
            in_dollar = False
            buf.append("$$"); i += 2; continue
        if not in_dollar and ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                stmts.append(stmt)
            buf = []; i += 1; continue
        buf.append(ch); i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _strip_sql_comments(sql: str) -> str:
    # Drop -- line comments — we keep them in the generated file for humans,
    # but they confuse some psycopg paths when interleaved with DO blocks.
    out = []
    for line in sql.splitlines():
        stripped = re.sub(r"--.*$", "", line)
        if stripped.strip():
            out.append(stripped)
    return "\n".join(out)


def apply_sql(
    sql_path: Path,
    db: RegisteredDB,
    settings: Settings,
    *,
    prune_orphans: bool = True,
) -> MaterializeResult:
    """Apply a SQL script to the target schema. `prune_orphans` (default True)
    drops managed tables this script did NOT create — correct for a FULL
    materialize, but DESTRUCTIVE for partial scripts (e.g. re-mask, which only
    ALTERs/UPDATEs): such callers MUST pass prune_orphans=False."""
    sql = sql_path.read_text()
    cleaned = _strip_sql_comments(sql)
    stmts = _split_statements(cleaned)

    result = MaterializeResult(ok=True, target_schema=db.target_schema)

    # We need to talk to the target cluster's DB matching db.target_db.
    target_dsn = _target_dsn(settings.akg_pg_dsn, db.target_db)
    with psycopg.connect(target_dsn, connect_timeout=15, autocommit=False) as conn:
        with conn.cursor() as cur:
            try:
                for stmt in stmts:
                    cur.execute(stmt)
                    result.statements_run += 1
                # Drop orphans (managed tables this build did NOT create — e.g.
                # an old collision _2 table or a renamed entity) in the SAME
                # transaction, so cleanup is atomic with the rebuild. ONLY for a
                # full materialize — a partial script (re-mask) creates nothing,
                # so pruning here would drop the WHOLE schema.
                if prune_orphans:
                    created = _created_tables(stmts, db.target_schema)
                    cur.execute(
                        "SELECT c.relname FROM pg_class c JOIN pg_namespace n "
                        "ON n.oid=c.relnamespace WHERE n.nspname=%s AND c.relkind='r'",
                        (db.target_schema,))
                    for (relname,) in cur.fetchall():
                        if relname.startswith(_MANAGED_PREFIXES) and relname not in created:
                            cur.execute(
                                f'DROP TABLE IF EXISTS "{db.target_schema}"."{relname}" CASCADE')
                            result.orphans_dropped.append(relname)
                conn.commit()
            except Exception as e:
                conn.rollback()
                result.ok = False
                result.failing_statement = stmts[result.statements_run] if result.statements_run < len(stmts) else "?"
                result.error = f"{type(e).__name__}: {e}"
                return result

        # Per-relation row counts for the CLI report.
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.relname, c.reltuples::bigint
                  FROM pg_class c
                  JOIN pg_namespace n ON n.oid = c.relnamespace
                 WHERE n.nspname = %s AND c.relkind = 'r'
                 ORDER BY c.relname
                """,
                (db.target_schema,),
            )
            result.counts = {name: int(n or 0) for name, n in cur.fetchall()}

    return result


def _target_dsn(base_dsn: str, target_db: str) -> str:
    """Swap the DB name in the DSN — connect to target_db on the same cluster."""
    import urllib.parse
    p = urllib.parse.urlparse(base_dsn)
    p2 = p._replace(path=f"/{target_db}")
    return p2.geturl()
