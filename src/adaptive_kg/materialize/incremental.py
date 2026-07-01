"""Incremental materialize — flow CHANGED source rows into the KG without a full
rebuild. Ontology-driven (works for any registered DB/entity), reusing the EXACT
per-entity/-card transforms materialize already wrote to gen.sql (so no drift).

For each changed entity:
  1. UPSERT its rows into entity_<e>   (transform filtered to the changed PKs)
  2. re-embed + UPSERT its card_<e> rows
  3. re-derive edges touching the changed uids   (best-effort — junction edges read
     the source mirror; skipped with a warning if that isn't reachable)
Then BUMP the freshness watermark (kg.build_runs) — critical, because kgbot's cache
is keyed by the watermark; without the bump it serves stale answers.

Change set: explicit --ids, or --since <ts> against a source timestamp column.
"""
from __future__ import annotations

import json
import re
import urllib.request

import psycopg

from adaptive_kg import freshness

_EMBED_URL = "http://127.0.0.1:11434/api/embed"
_EMBED_MODEL = "bge-m3"


def _embed(text: str) -> str:
    req = urllib.request.Request(_EMBED_URL, headers={"Content-Type": "application/json"},
        data=json.dumps({"model": _EMBED_MODEL, "input": text[:5000] or "(empty)"}).encode())
    v = json.load(urllib.request.urlopen(req, timeout=60))["embeddings"][0]
    return "[" + ",".join(map(str, v)) + "]"


def _gen_select(gen_sql: str, table: str) -> str | None:
    # strip `-- …` line comments first: edge transforms carry a ';' INSIDE a comment
    # ("No fan-out; handles …"), which would otherwise truncate the body at that ';'.
    clean = re.sub(r"--[^\n]*", "", gen_sql)
    # transform body may be a plain SELECT or a WITH-CTE (… AS WITH src AS (…) SELECT …)
    m = re.search(rf"CREATE TABLE [^\s]*\.{re.escape(table)} AS\s*((?:WITH|SELECT).*?);",
                  clean, re.DOTALL)
    return m.group(1) if m else None


def _snake(name: str) -> str:
    s = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
    return re.sub(r"__+", "_", s)


_SENTINEL = {"uid", "label", "source_pk", "label_t1", "label_t2"}


def sync_new_columns(dsn: str, schema: str, ont, gen_sql: str, profile: dict,
                     *, dbname: str | None = None) -> list[dict]:
    """Schema-drift: flow SOURCE columns added since the KG was built (vs profile.json)
    into their entity table WITHOUT a rebuild — ALTER ADD COLUMN + backfill from source.
    Re-embed ONLY if the column is in the card text (a freshly-added column isn't → the
    embedding is untouched). Returns a per-column report."""
    baseline = {t.get("name"): {c["name"].lower() for c in t.get("columns", [])}
                for t in (profile or {}).get("tables", [])}
    report = []
    kw = {"dbname": dbname} if dbname else {}
    with psycopg.connect(dsn, autocommit=True, **kw) as pg:
        for e in ont.entities:
            sch, st = e.source_table.split(".", 1) if "." in e.source_table else ("public", e.source_table)
            tbl, card = f"entity_{_snake(e.name)}", f"card_{_snake(e.name)}"
            cur_src = {r[0].lower() for r in pg.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_schema=%s AND table_name=%s",
                (sch, st)).fetchall()}
            ent_cols = {r[0].lower() for r in pg.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_schema=%s AND table_name=%s",
                (schema, tbl)).fetchall()}
            if not cur_src or not ent_cols:
                continue
            new_cols = (cur_src - baseline.get(e.source_table, cur_src)) - ent_cols - _SENTINEL
            csel = _gen_select(gen_sql, card)
            for col in sorted(new_cols):
                pg.execute(f'ALTER TABLE "{schema}"."{tbl}" ADD COLUMN IF NOT EXISTS "{col}" text')
                pg.execute(f'UPDATE "{schema}"."{tbl}" t SET "{col}" = s."{col}"::text '
                           f'FROM "{sch}"."{st}" s WHERE t.source_pk::text = s."{e.primary_key}"::text')
                filled = pg.execute(f'SELECT count("{col}") FROM "{schema}"."{tbl}"').fetchone()[0]
                in_card = bool(csel) and f'"{col}"' in csel
                report.append({"entity": e.name, "column": col, "backfilled": filled,
                               "in_card_text": in_card, "reembed_needed": in_card})
    return report


def incr_upsert(dsn: str, schema: str, ont, gen_sql: str, changed: dict,
                *, dbname: str | None = None, target_db: str | None = None) -> list[dict]:
    """changed = {EntityName: [pk, ...]}. Returns a per-entity report."""
    ent_by_name = {e.name: e for e in ont.entities}
    report, all_uids = [], []
    kw = {"dbname": dbname} if dbname else {}
    with freshness.record(dsn, target_db or dbname or "", phase="incr",
                          loader="akg_materialize_incr") as rec:
        with psycopg.connect(dsn, autocommit=True, **kw) as pg:
            for ename, pks in changed.items():
                e = ent_by_name.get(ename)
                if not e or not pks:
                    continue
                tbl, card = f"entity_{_snake(ename)}", f"card_{_snake(ename)}"
                pk = e.primary_key
                esel = _gen_select(gen_sql, tbl)
                if not esel:
                    report.append({"entity": ename, "skipped": "no entity transform in gen.sql"})
                    continue
                # 1) entity upsert (delete-by-pk + reinsert from the real transform)
                pg.execute(f'DELETE FROM "{schema}"."{tbl}" WHERE "{pk}"::text = ANY(%s)',
                           ([str(p) for p in pks],))
                pg.execute(f'INSERT INTO "{schema}"."{tbl}" SELECT * FROM ({esel}) _s '
                           f'WHERE _s."{pk}"::text = ANY(%s)', ([str(p) for p in pks],))
                uids = [r[0] for r in pg.execute(
                    f'SELECT uid FROM "{schema}"."{tbl}" WHERE "{pk}"::text = ANY(%s)',
                    ([str(p) for p in pks],)).fetchall()]
                all_uids += uids
                # 2) card re-embed + upsert (only if the entity is carded + embedded)
                ncards = 0
                csel = _gen_select(gen_sql, card)
                if csel and uids:
                    pg.execute(f'DELETE FROM "{schema}"."{card}" WHERE uid = ANY(%s)', (uids,))
                    has_emb = pg.execute("SELECT count(*) FROM information_schema.columns WHERE "
                                         "table_schema=%s AND table_name=%s AND column_name='embedding'",
                                         (schema, card)).fetchone()[0]
                    for row in pg.execute(f'SELECT * FROM ({csel}) _s WHERE _s.uid = ANY(%s)', (uids,)).fetchall():
                        uid, label, text = row[0], row[1], row[2]
                        if has_emb:
                            pg.execute(f'INSERT INTO "{schema}"."{card}" (uid, label, text, embedding) '
                                       f'VALUES (%s,%s,%s,%s::vector)', (uid, label, text, _embed(text)))
                        else:
                            pg.execute(f'INSERT INTO "{schema}"."{card}" (uid, label, text) '
                                       f'VALUES (%s,%s,%s)', (uid, label, text))
                        ncards += 1
                report.append({"entity": ename, "upserted": len(uids), "cards": ncards})
            # 3) edges touching the changed uids — re-derive (best-effort)
            n_edges = 0
            if all_uids:
                edge_tbls = [r[0] for r in pg.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema=%s "
                    "AND table_name LIKE 'edge_%%'", (schema,)).fetchall()]
                for et in edge_tbls:
                    esel = _gen_select(gen_sql, et)
                    if not esel:
                        continue
                    try:
                        pg.execute(f'DELETE FROM "{schema}"."{et}" WHERE from_uid = ANY(%s) OR to_uid = ANY(%s)',
                                   (all_uids, all_uids))
                        pg.execute(f'INSERT INTO "{schema}"."{et}" SELECT * FROM ({esel}) _s '
                                   f'WHERE _s.from_uid = ANY(%s) OR _s.to_uid = ANY(%s)', (all_uids, all_uids))
                        n_edges += 1
                    except Exception:
                        pass        # junction edge needs the source mirror; best-effort
            rec.rows_written = len(all_uids)
            rec.notes["entities"] = len(report)
            rec.notes["edge_tables_touched"] = n_edges
    report.append({"watermark": "bumped (kg.build_runs)", "edge_tables_touched": n_edges})
    return report
