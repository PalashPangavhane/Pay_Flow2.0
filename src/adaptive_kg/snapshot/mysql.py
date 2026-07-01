"""MySQL source adapter for `akg snapshot`.

Reads BASE TABLEs from MySQL (PyMySQL — pure python, no native deps) and writes
them into the target Postgres DB via `COPY`. Skips views (their definitions
often reference tables outside the granted scope and would fail with access-
denied; views also can't be queried with `DESCRIBE` reliably from a constrained
user).

Type mapping is conservative — unknown types fall back to TEXT. Sufficient for
the analytics datasets we've seen (flat reporting tables, BVA, expense, PO).
For more exotic types (POINT, SET, geometry), extend `TYPE_MAP` below.
"""

from __future__ import annotations

import urllib.parse
from typing import Any

import psycopg


# MySQL -> Postgres type prefix table. First match wins (order matters:
# `tinyint(1)` BOOLEAN before generic `tinyint`).
TYPE_MAP: list[tuple[str, str]] = [
    ("tinyint(1)",       "BOOLEAN"),
    ("int unsigned",     "BIGINT"),
    ("bigint unsigned",  "NUMERIC"),
    ("tinyint unsigned", "SMALLINT"),
    ("tinyint",          "SMALLINT"),
    ("mediumint",        "INTEGER"),
    ("smallint",         "SMALLINT"),
    ("bigint",           "BIGINT"),
    ("int",              "INTEGER"),
    ("varchar",          "TEXT"),
    ("char",             "TEXT"),
    ("longtext",         "TEXT"),
    ("mediumtext",       "TEXT"),
    ("text",             "TEXT"),
    ("datetime",         "TIMESTAMP"),
    ("timestamp",        "TIMESTAMP"),
    ("date",             "DATE"),
    ("time",             "TIME"),
    ("decimal",          "NUMERIC"),
    ("double",           "DOUBLE PRECISION"),
    ("float",            "REAL"),
    ("json",             "JSONB"),
    ("blob",             "BYTEA"),
    ("longblob",         "BYTEA"),
    ("mediumblob",       "BYTEA"),
    ("enum",             "TEXT"),
    ("set",              "TEXT"),
    ("bit",              "BYTEA"),
]


def _map_type(mysql_type: str) -> str:
    t = mysql_type.lower()
    for src, dst in TYPE_MAP:
        if t.startswith(src):
            return dst
    return "TEXT"


def _parse_dsn(dsn: str) -> dict[str, Any]:
    """Parse a mysql://user:pass@host:port/db DSN into PyMySQL connect kwargs."""
    p = urllib.parse.urlparse(dsn)
    if p.scheme.lower() not in {"mysql", "mysql+pymysql"}:
        raise ValueError(f"not a MySQL DSN: {dsn!r}")
    db = (p.path or "/").lstrip("/")
    if not db:
        raise ValueError(f"MySQL DSN missing /database: {dsn!r}")
    return {
        "host":     p.hostname or "127.0.0.1",
        "port":     p.port or 3306,
        "user":     urllib.parse.unquote(p.username or ""),
        "password": urllib.parse.unquote(p.password or ""),
        "database": db,
        "charset":  "utf8mb4",
    }


def snapshot(*, source_dsn: str, target_pg_dsn: str) -> dict[str, Any]:
    """Mirror a MySQL DB into the target Postgres DB.

    Caller is responsible for having already created the target DB and for
    rewriting the registry's DSN to point at it. This function only copies
    schema + data and runs ANALYZE.

    Returns a per-table stats dict: {table: rows_copied}.
    """
    # Import here so missing pymysql doesn't break the package's import-time.
    import pymysql

    mysql_cfg = _parse_dsn(source_dsn)
    src = pymysql.connect(**mysql_cfg)
    src_cur = src.cursor()

    # BASE TABLEs only — views often error out under the limited grant we use.
    src_cur.execute(
        "SELECT TABLE_NAME FROM information_schema.TABLES "
        "WHERE TABLE_SCHEMA=%s AND TABLE_TYPE='BASE TABLE' "
        "ORDER BY TABLE_NAME",
        (mysql_cfg["database"],),
    )
    tables = [r[0] for r in src_cur.fetchall()]

    counts: dict[str, int] = {}
    with psycopg.connect(target_pg_dsn, autocommit=False) as pgc, pgc.cursor() as pgcur:
        for tbl in tables:
            src_cur.execute(f"DESCRIBE `{tbl}`")
            cols = src_cur.fetchall()  # (Field, Type, Null, Key, Default, Extra)
            # Lowercase column identifiers on ingest. Sources (esp. denormalized
            # BI exports) often spell the same column inconsistently across tables
            # (Project_ID / project_id / Project_Id); normalizing makes the
            # case-sensitive join + dimension detectors work, and matches
            # Postgres's unquoted-identifier convention. COPY below is positional,
            # so column order (hence data alignment) is unaffected.
            pg_cols_ddl = ", ".join(f'"{c[0].lower()}" {_map_type(c[1])}' for c in cols)
            pgcur.execute(f"DROP TABLE IF EXISTS public.{tbl} CASCADE")
            pgcur.execute(f"CREATE TABLE public.{tbl} ({pg_cols_ddl})")

            src_cur.execute(f"SELECT * FROM `{tbl}`")
            rows = src_cur.fetchall()
            if rows:
                # psycopg.copy is fastest path; auto-handles None/NULL and Python types.
                with pgcur.copy(f'COPY public.{tbl} FROM STDIN') as cp:
                    for row in rows:
                        cp.write_row(row)
            counts[tbl] = len(rows)
        pgc.commit()

    # ANALYZE so pg_stats.null_frac populates for the adaptive-kg profiler.
    with psycopg.connect(target_pg_dsn, autocommit=True) as pgc, pgc.cursor() as cur:
        cur.execute("ANALYZE")

    src.close()
    return counts
