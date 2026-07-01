"""Read-only execution of guarded SQL with timeout + row limit.

Belt-and-braces safety: even though `guard` already proved the SQL is a
read-only SELECT, we ALSO:
  - SET TRANSACTION READ ONLY
  - SET statement_timeout to a hard cap
  - inject LIMIT <row_limit> if the SQL doesn't have one
The DB role granted to the SQL agent should ideally also have only SELECT
on `akg_*.*` (TODO once role isolation lands).
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass

import psycopg


@dataclass
class ExecResult:
    ok: bool
    columns: list[str]
    rows: list[tuple]
    truncated: bool
    elapsed_ms: int
    error: str = ""


_HAS_LIMIT_RE = re.compile(r"\bLIMIT\s+\d+\b", re.IGNORECASE)


def _target_dsn(base_dsn: str, target_db: str) -> str:
    p = urllib.parse.urlparse(base_dsn)
    return p._replace(path=f"/{target_db}").geturl()


def execute(
    sql: str,
    *,
    base_dsn: str,
    target_db: str,
    statement_timeout_ms: int = 30000,
    row_limit: int = 1000,
) -> ExecResult:
    if not _HAS_LIMIT_RE.search(sql):
        sql = sql + f" LIMIT {row_limit}"

    dsn = _target_dsn(base_dsn, target_db)
    import time
    t0 = time.time()
    try:
        with psycopg.connect(
            dsn,
            connect_timeout=10,
            options=f"-c statement_timeout={statement_timeout_ms}",
        ) as conn:
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute(sql)
                cols = [d.name for d in (cur.description or [])]
                rows = cur.fetchall()
        elapsed = int((time.time() - t0) * 1000)
        return ExecResult(
            ok=True,
            columns=cols,
            rows=rows,
            truncated=len(rows) >= row_limit,
            elapsed_ms=elapsed,
        )
    except Exception as e:
        elapsed = int((time.time() - t0) * 1000)
        return ExecResult(
            ok=False, columns=[], rows=[], truncated=False,
            elapsed_ms=elapsed, error=f"{type(e).__name__}: {e}",
        )
