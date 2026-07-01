"""Lexical retrieval over card_* tables in one registered DB's target schema.

v0 deliberately uses Postgres ts_vector — no embeddings. Reasons:
  - works the moment materialization finishes (no model load, no GPU)
  - keeps the chat layer cheap so we can iterate on the agent loop instead
  - upgrades to dense / hybrid later by swapping this module only
"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg

from adaptive_kg.config import Settings
from adaptive_kg.registry.db_registry import RegisteredDB


@dataclass
class Card:
    db_name: str
    uid: str
    label: str
    text: str
    rank: float


def _target_dsn(base_dsn: str, target_db: str) -> str:
    import urllib.parse
    p = urllib.parse.urlparse(base_dsn)
    return p._replace(path=f"/{target_db}").geturl()


def _card_tables(cur: psycopg.Cursor, schema: str) -> list[str]:
    cur.execute(
        """
        SELECT c.relname
          FROM pg_class c
          JOIN pg_namespace n ON n.oid = c.relnamespace
         WHERE n.nspname = %s AND c.relkind = 'r' AND c.relname LIKE 'card_%%'
         ORDER BY c.relname
        """,
        (schema,),
    )
    return [r[0] for r in cur.fetchall()]


def retrieve(
    *,
    query: str,
    db: RegisteredDB,
    settings: Settings,
    top_k: int = 8,
) -> list[Card]:
    """ts_rank across every card_* table in db.target_schema, union, top-k."""
    dsn = _target_dsn(settings.akg_pg_dsn, db.target_db)
    results: list[Card] = []
    with psycopg.connect(dsn, connect_timeout=10) as conn:
        with conn.cursor() as cur:
            tables = _card_tables(cur, db.target_schema)
            if not tables:
                return results
            unions = []
            for t in tables:
                unions.append(
                    f"SELECT uid, label, text, "
                    f"ts_rank(to_tsvector('english', text), plainto_tsquery('english', %s)) AS rank "
                    f"FROM {db.target_schema}.{t} "
                    f"WHERE to_tsvector('english', text) @@ plainto_tsquery('english', %s)"
                )
            sql = " UNION ALL ".join(unions) + " ORDER BY rank DESC LIMIT %s"
            params: list = []
            for _ in tables:
                params.extend([query, query])
            params.append(top_k)
            cur.execute(sql, params)
            for uid, label, text, rank in cur.fetchall():
                results.append(Card(db_name=db.name, uid=uid, label=label,
                                    text=text, rank=float(rank)))
    return results
