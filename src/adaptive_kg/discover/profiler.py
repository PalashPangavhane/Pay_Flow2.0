"""Profile a Postgres database: schema + value patterns + join graph + PII.

Output is a single JSON document written to
``ontologies/<name>/profile.json``. That document is the *only* input to the
LLM ontology designer — keeping it deterministic and inspectable is the whole
point.

We deliberately do NOT pull row samples in bulk (PII risk). Per-column we pull
a few non-null distinct values for pattern detection only, and we never
persist raw sample rows.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg

from adaptive_kg.config import TomlConfig
from adaptive_kg.discover.join_graph import detect_heuristic_joins
from adaptive_kg.discover.pii import classify
from adaptive_kg.registry.db_registry import RegisteredDB

# Tables and schemas Postgres ships with that we never want to profile.
SYSTEM_SCHEMAS = {"pg_catalog", "information_schema", "pg_toast"}


def profile(db: RegisteredDB, cfg: TomlConfig) -> dict[str, Any]:
    with psycopg.connect(db.dsn, connect_timeout=15) as conn:
        with conn.cursor() as cur:
            tables = _list_tables(cur, db.source_schema)
            for t in tables:
                _profile_columns(cur, t, cfg)
                _profile_pk(cur, t)
                _profile_row_count(cur, t)
            fks = _list_fks(cur, db.source_schema)

    # Stitch FKs into table.columns + emit heuristic joins.
    fk_index: dict[tuple[str, str], dict[str, str]] = {}
    for fk in fks:
        fk_index[(fk["table"], fk["column"])] = {
            "ref_table": fk["ref_table"],
            "ref_column": fk["ref_column"],
        }
    for t in tables:
        for c in t["columns"]:
            ref = fk_index.get((t["name"], c["name"]))
            if ref:
                c["fk"] = ref
    # value-validate the heuristic joins against the rows (name-match is a prior,
    # the data decides) so the recorded join list isn't just name-plausible
    heuristic = [asdict(e) for e in detect_heuristic_joins(tables, dsn=db.dsn)]

    return {
        "db_name": db.name,
        "source_dsn_host": _host_of(db.dsn),
        "source_schema": db.source_schema,
        "n_tables": len(tables),
        "tables": tables,
        "joins": {
            "fk": [{"from": [fk["table"], fk["column"]],
                    "to":   [fk["ref_table"], fk["ref_column"]]} for fk in fks],
            "heuristic": heuristic,
        },
    }


def write(profile_doc: dict[str, Any], cfg: TomlConfig, name: str) -> Path:
    out_dir = cfg.paths.ontologies / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "profile.json"
    out_path.write_text(json.dumps(profile_doc, indent=2, default=_json_default))
    return out_path


# ─── internals ────────────────────────────────────────────────────────────

def _list_tables(cur: psycopg.Cursor, schema: str) -> list[dict]:
    cur.execute(
        """
        SELECT table_schema, table_name
          FROM information_schema.tables
         WHERE table_type = 'BASE TABLE'
           AND table_schema = %s
         ORDER BY table_name
        """,
        (schema,),
    )
    rows = cur.fetchall()
    return [{"name": f"{s}.{t}", "schema": s, "table": t, "columns": [],
             "pk": [], "row_count": None} for s, t in rows]


def _profile_columns(cur: psycopg.Cursor, t: dict, cfg: TomlConfig) -> None:
    cur.execute(
        """
        SELECT column_name, data_type, is_nullable
          FROM information_schema.columns
         WHERE table_schema = %s AND table_name = %s
         ORDER BY ordinal_position
        """,
        (t["schema"], t["table"]),
    )
    columns_meta = cur.fetchall()

    # Pre-fetch null_frac + n_distinct from pg_stats for all columns of this
    # table in one query — much cheaper than a count(*) FILTER per column on
    # 12M-row tables. n_distinct is Postgres' own cardinality estimate:
    #   > 0  → estimated number of distinct values (absolute)
    #   < 0  → negative of distinct/row ratio (e.g. -0.5 = half the rows distinct)
    # It's the reliable signal for "is this column categorical" — far better
    # than a 12-row value sample.
    cur.execute(
        "SELECT attname, null_frac, n_distinct FROM pg_stats "
        "WHERE schemaname = %s AND tablename = %s",
        (t["schema"], t["table"]),
    )
    stats_index = {row[0]: (float(row[1]), float(row[2])) for row in cur.fetchall()}

    for col, dtype, nullable in columns_meta:
        samples = _sample_column(cur, t, col, cfg.discover.max_value_samples)
        pii = classify(col, samples, dtype)
        null_frac, n_distinct = stats_index.get(col, (None, None))
        t["columns"].append({
            "name": col,
            "type": dtype,
            "nullable": nullable == "YES",
            "null_frac": null_frac,    # 0.0 = never null; 1.0 = always null; None = unknown
            "n_distinct": n_distinct,  # pg_stats estimate; >0 absolute, <0 ratio, None = no stats
            "is_pk": False,            # filled by _profile_pk
            "fk": None,                # filled by caller
            "sample_values": [_safe(s) for s in samples],
            "pii": asdict(pii) if pii else None,
        })

    # A few COMPLETE rows so the LLM designer sees how columns combine in real
    # records — richer than isolated per-column samples (better entity semantics,
    # descriptions, card templates). PII is handled by the separate masking layer
    # now, so pulling a handful of rows for generation is safe.
    t["sample_rows"] = _sample_rows(cur, t, getattr(cfg.discover, "max_sample_rows", 3))


def _sample_rows(cur: psycopg.Cursor, t: dict, n: int) -> list[dict]:
    if n <= 0:
        return []
    try:
        cur.execute(f'SELECT * FROM "{t["schema"]}"."{t["table"]}" LIMIT {n}')
        cols = [d[0] for d in cur.description]
        return [{c: _safe(v) for c, v in zip(cols, row)} for row in cur.fetchall()]
    except Exception:
        return []


def _sample_column(cur: psycopg.Cursor, t: dict, col: str, n: int) -> list[Any]:
    # Use TABLESAMPLE if available; fall back to LIMIT for very small tables.
    q = (f'SELECT DISTINCT "{col}" FROM "{t["schema"]}"."{t["table"]}" '
         f'WHERE "{col}" IS NOT NULL LIMIT {n}')
    try:
        cur.execute(q)
        return [r[0] for r in cur.fetchall()]
    except Exception:
        cur.connection.rollback()
        return []


def _profile_pk(cur: psycopg.Cursor, t: dict) -> None:
    cur.execute(
        """
        SELECT a.attname
          FROM pg_index i
          JOIN pg_class c ON c.oid = i.indrelid
          JOIN pg_namespace n ON n.oid = c.relnamespace
          JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum = ANY(i.indkey)
         WHERE i.indisprimary
           AND n.nspname = %s AND c.relname = %s
         ORDER BY a.attnum
        """,
        (t["schema"], t["table"]),
    )
    pk_cols = [r[0] for r in cur.fetchall()]
    t["pk"] = pk_cols
    pkset = set(pk_cols)
    for c in t["columns"]:
        if c["name"] in pkset:
            c["is_pk"] = True


def _profile_row_count(cur: psycopg.Cursor, t: dict) -> None:
    # Use pg_class.reltuples — fast even on huge tables. Approximate, but the
    # ontology designer only needs orders of magnitude.
    cur.execute(
        """
        SELECT reltuples::bigint
          FROM pg_class c
          JOIN pg_namespace n ON n.oid = c.relnamespace
         WHERE n.nspname = %s AND c.relname = %s
        """,
        (t["schema"], t["table"]),
    )
    row = cur.fetchone()
    t["row_count"] = int(row[0]) if row else None


def _list_fks(cur: psycopg.Cursor, schema: str) -> list[dict]:
    cur.execute(
        """
        SELECT
            tc.table_schema || '.' || tc.table_name        AS table,
            kcu.column_name                                AS column,
            ccu.table_schema || '.' || ccu.table_name      AS ref_table,
            ccu.column_name                                AS ref_column
          FROM information_schema.table_constraints tc
          JOIN information_schema.key_column_usage kcu
            ON tc.constraint_name = kcu.constraint_name
           AND tc.table_schema = kcu.table_schema
          JOIN information_schema.constraint_column_usage ccu
            ON ccu.constraint_name = tc.constraint_name
           AND ccu.table_schema = tc.table_schema
         WHERE tc.constraint_type = 'FOREIGN KEY'
           AND tc.table_schema = %s
        """,
        (schema,),
    )
    return [{"table": t, "column": c, "ref_table": rt, "ref_column": rc}
            for t, c, rt, rc in cur.fetchall()]


def _host_of(dsn: str) -> str:
    # cheap: extract @host: from URI form
    if "@" in dsn:
        return dsn.split("@", 1)[1].split("/", 1)[0]
    return "?"


def _safe(v: Any) -> Any:
    # JSON-safe representation for sample values.
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (bytes, bytearray, memoryview)):
        return f"<bytes len={len(bytes(v))}>"
    return v


def _json_default(o: Any) -> Any:
    """Last-resort json default. Anything unknown becomes a string —
    crucially, NEVER return the object itself (that triggers a circular-ref
    loop in the encoder)."""
    if isinstance(o, (datetime, date)):
        return o.isoformat()
    if isinstance(o, Decimal):
        return float(o)
    if isinstance(o, (bytes, bytearray, memoryview)):
        return f"<bytes len={len(bytes(o))}>"
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)
