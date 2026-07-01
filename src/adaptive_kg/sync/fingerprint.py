"""Row-hash CDC (change-data-capture) — detect INSERT / UPDATE / DELETE on a source
table that has NO `updated_at` column, by comparing a content fingerprint per primary
key.

The fingerprint of a row = md5 over all of its column values (text-normalized, joined
with a unit-separator that can't occur in the data). Two rows with the same PK whose
fingerprints differ ⇒ the row was EDITED. PK only on one side ⇒ insert / delete.

WHERE the "baseline" (the before-image) comes from depends on how the mirror is
refreshed by snapshot-incr:

  * id-delta tables (snapshot only APPENDS new ids): the local MIRROR still holds the
    PRE-EDIT values for existing PKs, so we diff LIVE vs MIRROR directly — no stored
    state needed. This is how we catch edits the append-only path silently missed.

  * full-reload tables (snapshot TRUNCATE+COPY overwrites the mirror ⇒ mirror == live):
    there's no before-image left in the mirror, so we keep a stored fingerprint baseline
    (`kg.row_fingerprint`) recorded at apply time and diff LIVE vs that.

Engine-agnostic: fingerprints are computed in Python from text-cast values, so the same
function works against a MySQL live source and a Postgres mirror without depending on
each engine's md5()/decimal/date formatting matching.
"""
from __future__ import annotations

import hashlib

_US = "\x1f"          # ASCII unit separator — column delimiter that can't appear in data
_RS = "\x1e"          # record separator (unused placeholder for None vs '')


def _row_fp(values) -> str:
    parts = (_RS if v is None else str(v) for v in values)
    return hashlib.md5(_US.join(parts).encode("utf-8", "replace")).hexdigest()


def _textify(col: str, dialect: str) -> str:
    if dialect == "mysql":
        return f"CAST(`{col}` AS CHAR)"
    return f'"{col}"::text'


def shared_columns(live_cols: list[str], mirror_cols: list[str], *, exclude=()) -> list[str]:
    """Columns present on BOTH sides (case-insensitive), minus `exclude`. Ordered by the
    live side so both fingerprints hash the same columns in the same order."""
    mir = {c.lower() for c in mirror_cols}
    ex = {c.lower() for c in exclude}
    return [c for c in live_cols if c.lower() in mir and c.lower() not in ex]


def fingerprints(cur, table: str, pk: str, cols: list[str], *, dialect: str,
                 where: str | None = None) -> dict[str, str]:
    """{pk_value: row_fingerprint} for every row (optionally filtered by `where`).
    `cols` are hashed in the given order; `pk` is the key (cast to text)."""
    q = "`{}`" if dialect == "mysql" else '"{}"'
    sel = ", ".join([_textify(pk, dialect)] + [_textify(c, dialect) for c in cols])
    sql = f"SELECT {sel} FROM {q.format(table)}"
    if where:
        sql += f" WHERE {where}"
    cur.execute(sql)
    out = {}
    for row in cur.fetchall():
        out[row[0]] = _row_fp(row[1:])
    return out


def diff(live: dict[str, str], base: dict[str, str]) -> dict[str, list[str]]:
    """Compare two {pk: fp} maps. inserts = in live not base; deletes = in base not live;
    updates = in both with a different fingerprint."""
    lk, bk = set(live), set(base)
    return {
        "inserts": sorted(lk - bk),
        "deletes": sorted(bk - lk),
        "updates": sorted(pk for pk in (lk & bk) if live[pk] != base[pk]),
    }


# ---- stored baseline (for full-reload tables, where the mirror has no before-image) ----

def ensure_baseline(pg) -> None:
    pg.execute("CREATE SCHEMA IF NOT EXISTS kg")
    pg.execute("""CREATE TABLE IF NOT EXISTS kg.row_fingerprint (
        dbname text, src_table text, pk text, fp text, updated_at timestamptz DEFAULT now(),
        PRIMARY KEY (dbname, src_table, pk))""")


def load_baseline(pg, dbname: str, table: str) -> dict[str, str]:
    return {r[0]: r[1] for r in pg.execute(
        "SELECT pk, fp FROM kg.row_fingerprint WHERE dbname=%s AND src_table=%s",
        (dbname, table)).fetchall()}


def save_baseline(pg, dbname: str, table: str, fps: dict[str, str]) -> None:
    """Upsert the current fingerprints as the new before-image for next time."""
    ensure_baseline(pg)
    with pg.cursor() as cur:
        cur.executemany(
            "INSERT INTO kg.row_fingerprint (dbname,src_table,pk,fp,updated_at) "
            "VALUES (%s,%s,%s,%s,now()) "
            "ON CONFLICT (dbname,src_table,pk) DO UPDATE SET fp=EXCLUDED.fp, updated_at=now()",
            [(dbname, table, pk, fp) for pk, fp in fps.items()])
