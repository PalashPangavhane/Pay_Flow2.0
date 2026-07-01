"""Incremental snapshot — refresh the local mirror from the LIVE source without a
full re-pull. Per table:
  * auto-increment id  -> DELTA pull (rows with id > max(id in mirror)), append.
  * no auto-increment  -> if the live count differs, FULL reload of that table
    (no monotonic key to delta on; the honest fallback).
Returns a per-table report. Reads the live source via the archived source_dsn.

MySQL source is the common case here (finance/mbtest); postgres source also handled.
Caller decides the mirror DSN (use a throwaway copy to test, finance_local to apply).
"""
from __future__ import annotations

import urllib.parse

import psycopg


def _live_cursor(live_dsn: str):
    u = urllib.parse.urlparse(live_dsn)
    if u.scheme.startswith("mysql"):
        import pymysql
        cx = pymysql.connect(host=u.hostname, port=u.port or 3306, user=u.username,
                             password=urllib.parse.unquote(u.password or ""),
                             database=u.path.lstrip("/"), connect_timeout=10, read_timeout=120)
        return cx, cx.cursor(), u.path.lstrip("/"), "mysql"
    cx = psycopg.connect(live_dsn)
    return cx, cx.cursor(), u.path.lstrip("/"), "postgres"


def _autoinc_col(cur, kind, db, table):
    if kind == "mysql":
        cur.execute("SELECT column_name FROM information_schema.columns WHERE table_schema=%s "
                    "AND table_name=%s AND extra LIKE '%%auto_increment%%'", (db, table))
    else:
        cur.execute("SELECT a.attname FROM pg_index i JOIN pg_attribute a ON a.attrelid=i.indrelid "
                    "AND a.attnum=ANY(i.indkey) WHERE i.indrelid=%s::regclass AND i.indisprimary "
                    "AND pg_get_serial_sequence(%s,a.attname) IS NOT NULL", (table, table))
    r = cur.fetchone()
    return r[0] if r else None


def incr_snapshot(live_dsn: str, mirror_dsn: str, *, tables: list | None = None) -> list[dict]:
    rep = []
    lcx, lc, ldb, kind = _live_cursor(live_dsn)
    q = "`{}`" if kind == "mysql" else '"{}"'
    try:
        with psycopg.connect(mirror_dsn, autocommit=True) as m:
            tbls = tables or [r[0] for r in m.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname='public'").fetchall()]
            for t in tbls:
                idc = _autoinc_col(lc, kind, ldb, t)
                # column list from the live table (preserve case for the live query)
                if kind == "mysql":
                    lc.execute("SELECT column_name FROM information_schema.columns WHERE "
                               "table_schema=%s AND table_name=%s ORDER BY ordinal_position", (ldb, t))
                else:
                    lc.execute("SELECT column_name FROM information_schema.columns WHERE "
                               "table_schema='public' AND table_name=%s ORDER BY ordinal_position", (t,))
                cols = [r[0] for r in lc.fetchall()]
                if not cols:
                    continue
                if idc:                                            # DELTA by id
                    base = m.execute(f'SELECT max(("{idc.lower()}")::bigint) FROM public."{t}"').fetchone()[0] or 0
                    lc.execute(f'SELECT {",".join(q.format(c) for c in cols)} FROM '
                               f'{q.format(t)} WHERE {q.format(idc)} > %s', (base,))
                    rows = lc.fetchall()
                    if rows:
                        with m.cursor().copy(
                                f'COPY public."{t}" ({",".join(chr(34)+c.lower()+chr(34) for c in cols)}) FROM STDIN') as cp:
                            for r in rows:
                                cp.write_row([None if v is None else str(v) for v in r])
                    rep.append({"table": t, "mode": "delta", "id": idc, "baseline": base, "appended": len(rows)})
                else:                                              # FULL reload if changed
                    lc.execute(f"SELECT COUNT(*) FROM {q.format(t)}"); live_n = lc.fetchone()[0]
                    mir_n = m.execute(f'SELECT count(*) FROM public."{t}"').fetchone()[0]
                    if live_n == mir_n:
                        rep.append({"table": t, "mode": "skip (no count change)", "rows": mir_n})
                        continue
                    m.execute(f'TRUNCATE public."{t}"')
                    lc.execute(f'SELECT {",".join(q.format(c) for c in cols)} FROM {q.format(t)}')
                    with m.cursor().copy(
                            f'COPY public."{t}" ({",".join(chr(34)+c.lower()+chr(34) for c in cols)}) FROM STDIN') as cp:
                        for r in lc.fetchall():
                            cp.write_row([None if v is None else str(v) for v in r])
                    rep.append({"table": t, "mode": "full-reload", "was": mir_n, "now": live_n})
    finally:
        lcx.close()
    return rep
