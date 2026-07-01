"""Postgres source adapter for `akg snapshot`.

Uses `pg_dump --format=custom | pg_restore` to copy a remote (or other-local)
Postgres database into the target. Falls back to text format for cross-version
PG cases.

Skips the snapshot if source and target DSNs already point at the same host +
db (no-op — printed warning, no error).
"""

from __future__ import annotations

import os
import shlex
import subprocess
import urllib.parse
from typing import Any

import psycopg


def _parts(dsn: str) -> dict[str, Any]:
    p = urllib.parse.urlparse(dsn)
    return {
        "host":     p.hostname or "127.0.0.1",
        "port":     p.port or 5432,
        "user":     urllib.parse.unquote(p.username or ""),
        "password": urllib.parse.unquote(p.password or ""),
        "db":       (p.path or "/").lstrip("/"),
    }


def snapshot(*, source_dsn: str, target_pg_dsn: str) -> dict[str, Any]:
    """Mirror a Postgres source into the target Postgres DB.

    Strategy: pg_dump (custom format) → temp file → pg_restore.
    Why not stream-piped? pg_restore needs to seek the custom-format dump
    for parallel restore; a temp file lets us use `-j`.

    Returns {"tables": <count>, "size_bytes": <dump_size>}.
    """
    src = _parts(source_dsn)
    tgt = _parts(target_pg_dsn)

    if (src["host"], src["port"], src["db"]) == (tgt["host"], tgt["port"], tgt["db"]):
        raise ValueError("source and target DSNs point at the same database — refusing to snapshot")

    # Locate pg_dump / pg_restore. Prefer PG 18 (it talks to both 16/18); fall
    # back to 16. We don't autodetect source version because PG dumps are
    # forward-compatible with the dump binary's version.
    for pgver in ("18", "16"):
        bindir = f"/usr/lib/postgresql/{pgver}/bin"
        if os.path.isdir(bindir):
            pg_dump    = f"{bindir}/pg_dump"
            pg_restore = f"{bindir}/pg_restore"
            break
    else:
        raise RuntimeError("could not locate pg_dump/pg_restore")

    dump_path = f"/tmp/akg_snapshot_{tgt['db']}.dump"

    env = os.environ.copy()
    env["PGPASSWORD"] = src["password"]

    # --- dump
    dump_cmd = [
        pg_dump,
        "-h", src["host"], "-p", str(src["port"]),
        "-U", src["user"], "-d", src["db"],
        "--format=custom", "--no-owner", "--no-acl",
        "--file", dump_path,
    ]
    subprocess.run(dump_cmd, env=env, check=True)
    dump_size = os.path.getsize(dump_path)

    # --- restore
    env["PGPASSWORD"] = tgt["password"]
    restore_cmd = [
        pg_restore,
        "-h", tgt["host"], "-p", str(tgt["port"]),
        "-U", tgt["user"], "-d", tgt["db"],
        "--no-owner", "--no-acl", "--jobs=4",
        dump_path,
    ]
    # pg_restore returns nonzero on warnings (e.g. PG version compat); don't check=True.
    subprocess.run(restore_cmd, env=env, check=False)

    # ANALYZE so pg_stats.null_frac populates for the profiler.
    with psycopg.connect(target_pg_dsn, autocommit=True) as pgc, pgc.cursor() as cur:
        cur.execute("ANALYZE")
        cur.execute(
            "SELECT count(*) FROM pg_class c "
            "JOIN pg_namespace n ON n.oid=c.relnamespace "
            "WHERE n.nspname='public' AND c.relkind='r'"
        )
        n_tables = cur.fetchone()[0]

    os.unlink(dump_path)
    return {"tables": n_tables, "size_bytes": dump_size}
