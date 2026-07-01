"""Postgres sink: write generated frames into the source DB adaptive-kg reads.

Creates the schema (schema.sql), then COPY-loads each frame. Idempotent —
re-running drops and recreates the tables so the source is always clean.

The target DB is the one adaptive-kg's `akg register` + `akg snapshot` will
read from. For a fully self-contained PayFlow run we write directly into it
(no external snapshot step needed).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .generator import GeneratedData

_SCHEMA_SQL = Path(__file__).parent / "schema.sql"


def ensure_database(admin_dsn: str, db_name: str) -> None:
    """CREATE DATABASE if it doesn't exist (connects to the maintenance DB)."""
    import psycopg

    with psycopg.connect(admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
        if cur.fetchone() is None:
            cur.execute(f'CREATE DATABASE "{db_name}"')


def write_to_postgres(data: GeneratedData, *, dsn: str, schema: str = "public") -> dict:
    """Apply schema.sql then COPY each frame into ``dsn``. Returns per-table
    row counts."""
    import psycopg

    counts: dict[str, int] = {}
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
        # Apply schema.sql (idempotent via CREATE IF NOT EXISTS + DROP CASCADE
        # would lose data, so we rely on IF NOT EXISTS and TRUNCATE before load).
        sql = _SCHEMA_SQL.read_text()
        cur.execute(sql)

        frames = {
            "merchant": data.merchant,
            "account": data.account,
            "card": data.card,
            "beneficiary": data.beneficiary,
            "transaction": data.transaction,
        }
        for name, frame in frames.items():
            # Truncate so re-runs are clean without dropping (keeps schema/indexes).
            cur.execute(f'TRUNCATE TABLE "{schema}"."{name}" RESTART IDENTITY CASCADE')
            if frame.height == 0:
                counts[name] = 0
                continue
            # COPY via BytesIO buffer — fastest path for bulk load.
            import io

            buf = io.BytesIO()
            frame.write_csv(buf)
            buf.seek(0)
            cols = ", ".join(frame.columns)
            with cur.copy(f'COPY "{schema}"."{name}" ({cols}) FROM STDIN WITH (FORMAT csv, HEADER true)') as cp:
                cp.write(buf.read())
            counts[name] = frame.height
    return counts
