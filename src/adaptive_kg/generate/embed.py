"""Build-time card embedding for kgbot's vector/hybrid T2 search.

Embeds each card_* table's BASE `text` column (the most-masked, public-tier
floor — so query-time ranking never sees content above the caller's tier) into
a pgvector `embedding` column with a per-table HNSW index. Idempotent and
resumable: ADD COLUMN IF NOT EXISTS and only embeds rows whose embedding is
still NULL, so re-running after a partial run (or after new rows) costs nothing
for already-embedded rows.

The NaN fix is baked in: bge-m3 emits NaN embeddings for some masked-gap card
texts, which makes Ollama 500 the whole batch. We substitute the ••• mask for a
real token and, if a batch still fails, split it down to per-item so one bad row
can't stall the build (the rare unfixable row is skipped, never fatal).

Embedder defaults to Ollama bge-m3; override with AKG_EMBEDDINGS_URL /
AKG_EMBEDDINGS_MODEL.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

EMBED_DIM = 1024                       # bge-m3
_MAXCHARS = 4000


def _url() -> str:
    return os.environ.get("AKG_EMBEDDINGS_URL", "http://127.0.0.1:11434").rstrip("/")


def _model() -> str:
    return os.environ.get("AKG_EMBEDDINGS_MODEL", "bge-m3")


def _prep(t: str | None) -> str:
    """••• → [redacted]: avoids the bge-m3 NaN bug and is a better masked signal."""
    return ((t or " ").replace("•••", "[redacted]").replace("•", "") or " ")[:_MAXCHARS]


def _post(payload: dict) -> list:
    """Retry only connection/timeout errors. An HTTP error here is the
    deterministic bge-m3 NaN bug — retrying never helps, so raise to split fast."""
    for k in range(3):
        try:
            req = urllib.request.Request(
                _url() + "/api/embed",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=120).read())["embeddings"]
        except urllib.error.HTTPError:
            raise
        except Exception:
            time.sleep(1.5 * (k + 1))
    raise RuntimeError("embed connection failed after retries")


def embed_batch(texts: list[str], *, model: str | None = None) -> list:
    """Embed a batch; on the NaN-500 failure, split to per-item so one bad row
    can't kill the batch. Returns [vector|None] aligned with texts."""
    payload_model = model or _model()
    clean = [_prep(t) for t in texts]
    try:
        return _post({"model": payload_model, "input": clean})
    except urllib.error.HTTPError:
        if len(clean) == 1:
            return [None]
        mid = len(clean) // 2
        return embed_batch(texts[:mid], model=payload_model) + embed_batch(texts[mid:], model=payload_model)


def _vec_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def embed_card_tables(target_dsn: str, schema: str, *, batch: int = 128,
                      only: set[str] | None = None, cap: int | None = None,
                      log=print) -> tuple[int, int]:
    """Add + populate `embedding` on card_* tables in `schema`, then build HNSW
    indexes. Returns (rows_embedded, rows_skipped).

    The `embedding` column is added to ALL card tables up front (a cheap ALTER),
    BEFORE any populate — kgbot's vector search UNIONs `embedding` across every
    card table, so the column must exist everywhere or the query errors. This
    also makes the populate phase interruption-safe (unfilled rows are just NULL,
    which the search filters out). `only` restricts which tables get POPULATED
    (the column is still added everywhere), so a showcase table can be embedded
    without paying for every giant fact table."""
    import psycopg

    embedded = skipped = 0
    with psycopg.connect(target_dsn, connect_timeout=15, autocommit=True) as conn:
        cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cards = [r[0] for r in cur.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema=%s AND table_name LIKE 'card_%%' ORDER BY table_name",
            (schema,)).fetchall()]
        if not cards:
            log(f"  no card_* tables in {schema} — nothing to embed")
            return 0, 0

        # Phase 1 — column exists on EVERY card table (keeps the search UNION valid)
        for t in cards:
            cur.execute(f'ALTER TABLE "{schema}"."{t}" ADD COLUMN IF NOT EXISTS embedding vector({EMBED_DIM})')

        # Phase 2 — populate (optionally only a subset) + index. `cap` embeds a
        # RANDOM sample of up to `cap` rows per table (bounded storage that still
        # gives representative coverage of every table, regardless of its size).
        targets = [t for t in cards if (only is None or t in only)]
        for t in targets:
            q = f'SELECT uid, text FROM "{schema}"."{t}" WHERE text IS NOT NULL AND embedding IS NULL'
            if cap:
                q += f' ORDER BY random() LIMIT {int(cap)}'
            rows = cur.execute(q).fetchall()
            if rows:
                t0 = time.time()
                for i in range(0, len(rows), batch):
                    chunk = rows[i:i + batch]
                    embs = embed_batch([r[1] for r in chunk])
                    updates = [(_vec_literal(e), uid) for (uid, _), e in zip(chunk, embs) if e is not None]
                    skipped += sum(1 for e in embs if e is None)
                    if updates:
                        cur.executemany(
                            f'UPDATE "{schema}"."{t}" SET embedding=%s::vector WHERE uid=%s', updates)
                        embedded += len(updates)
                log(f"  {t}: embedded {len(rows)} rows in {time.time()-t0:.0f}s")
            cur.execute(f'CREATE INDEX IF NOT EXISTS "{t}_emb_hnsw" ON "{schema}"."{t}" '
                        f'USING hnsw (embedding vector_cosine_ops)')
            cur.execute(f'ANALYZE "{schema}"."{t}"')

    return embedded, skipped


def _pascal(table: str) -> str:
    base = table[len("entity_"):] if table.startswith("entity_") else table
    return "".join(p.capitalize() for p in base.split("_") if p)


# Structural / opaque columns carry no semantic signal worth embedding.
_COL_SKIP = {"uid", "label", "source_pk", "id", "embedding",
             "label_t1", "label_t2", "text_t1", "text_t2", "index_status"}


def embed_column_vectors(target_dsn: str, schema: str, *, sample: int = 12,
                         log=print) -> int:
    """One vector per entity COLUMN, embedded from `Entity . column : sampled
    distinct values`. ~hundreds of vectors / KG (≈ MB) — cheap, and the sampled
    values make each column vector DATA-aware (so 'pay'/'earnings' can match a
    `salary` column, and the kgbot can show real example values). Returns the
    number of column vectors built. Idempotent (upsert)."""
    import psycopg

    built = 0
    with psycopg.connect(target_dsn, connect_timeout=15, autocommit=True) as conn:
        cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(f'''CREATE TABLE IF NOT EXISTS "{schema}".column_vec(
            table_name text, column_name text, sample_values text,
            embedding vector({EMBED_DIM}), PRIMARY KEY(table_name, column_name))''')
        cols = cur.execute(
            """SELECT table_name, column_name FROM information_schema.columns
               WHERE table_schema=%s AND table_name LIKE 'entity_%%'
               ORDER BY table_name, ordinal_position""", (schema,)).fetchall()

        specs = []   # (table, column, sample_values, descriptor)
        for tbl, col in cols:
            if col in _COL_SKIP or col.endswith(("_t1", "_t2", "_value")):
                continue
            ent = _pascal(tbl)
            try:
                # MOST-FREQUENT distinct values (one scan via hash-agg) — not the
                # first physical rows, which are skewed to whatever value the table
                # happens to start with (that bug stored only 1 of 8 source values).
                vals = [str(r[0])[:40] for r in cur.execute(
                    f'SELECT "{col}" FROM "{schema}"."{tbl}" WHERE "{col}" IS NOT NULL '
                    f'GROUP BY "{col}" ORDER BY count(*) DESC LIMIT {sample}').fetchall()]
            except Exception:
                vals = []
            samp = ", ".join(vals)
            desc = f"{ent} . {col.replace('_', ' ')}" + (f" : {samp}" if samp else "")
            specs.append((tbl, col, samp, desc))

        for (tbl, col, samp, desc), e in zip(specs, embed_batch([s[3] for s in specs])):
            if e is None:
                continue
            cur.execute(
                f'''INSERT INTO "{schema}".column_vec(table_name, column_name, sample_values, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    ON CONFLICT (table_name, column_name)
                    DO UPDATE SET sample_values=EXCLUDED.sample_values, embedding=EXCLUDED.embedding''',
                (tbl, col, samp, _vec_literal(e)))
            built += 1
        log(f"  {built} column vectors written to {schema}.column_vec")
    return built
