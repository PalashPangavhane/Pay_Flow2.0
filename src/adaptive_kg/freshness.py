"""Build-watermark writer for kgbot's T5 freshness tunnel.

kgbot reads `kg.build_runs` to answer "as of when" questions. Without an
entry per materialize run, kgbot returns `Watermark(built_at=None)` and the
chatbot says "freshness unknown". This module writes one row per build.

The table is owned by kgbot's friend's pipeline historically; we CREATE IF
NOT EXISTS so a fresh cluster also gets it.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse, urlunparse


_TABLE_SQL = """
CREATE SCHEMA IF NOT EXISTS kg;
CREATE TABLE IF NOT EXISTS kg.build_runs (
  id                       bigserial PRIMARY KEY,
  phase                    text,
  loader                   text,
  last_source_updated_at   timestamptz,
  last_row_id              bigint,
  rows_written             bigint,
  started_at               timestamptz,
  finished_at              timestamptz,
  status                   text,
  error                    text,
  notes                    jsonb
);
"""


def _swap_db(base_dsn: str, target_db: str) -> str:
    """Swap the DB name in a postgresql:// DSN. Same cluster, different DB."""
    p = urlparse(base_dsn)
    return urlunparse(p._replace(path=f"/{target_db}"))


def ensure_table(conn) -> None:
    """Idempotent: kg schema + kg.build_runs table both created if missing."""
    conn.execute(_TABLE_SQL)


@dataclass
class BuildRunRecorder:
    """Accumulates row counts + notes during a build; written on commit()."""
    rows_written: int = 0
    notes: dict[str, Any] = field(default_factory=dict)


@contextmanager
def record(base_dsn: str, target_db: str, *, phase: str, loader: str):
    """Context manager that writes one kg.build_runs row covering the block.

    Usage:
        with freshness.record(dsn, "magicbus_kg",
                              phase="build", loader="akg_materialize") as rec:
            ... do work ...
            rec.rows_written = total_rows
            rec.notes["entity_count"] = 38

    On exception inside the block, the row is still written with
    status='error' + the error message, then the exception re-raises so
    the caller can react. Connection failures during the write attempt are
    silently swallowed — the build itself succeeded, watermark is best-effort.
    """
    import psycopg

    rec = BuildRunRecorder()
    started_at = datetime.now(timezone.utc)
    err: str | None = None
    try:
        yield rec
        status = "ok"
    except Exception as e:
        status = "error"
        err = str(e)[:500]
        raise
    finally:
        finished_at = datetime.now(timezone.utc)
        try:
            dsn = _swap_db(base_dsn, target_db)
            with psycopg.connect(dsn, connect_timeout=8, autocommit=True) as conn:
                ensure_table(conn)
                conn.execute(
                    """INSERT INTO kg.build_runs
                       (phase, loader, rows_written, started_at, finished_at,
                        status, error, notes)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)""",
                    (phase, loader, rec.rows_written, started_at, finished_at,
                     status, err, json.dumps(rec.notes)),
                )
        except Exception:
            # Watermark is best-effort — if the cluster is down, the original
            # build outcome still propagates via the outer raise (if any).
            pass
