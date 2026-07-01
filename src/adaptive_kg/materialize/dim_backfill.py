"""Inferred dimension members — a dimension should contain EVERY member its facts
reference. When a fact carries a key the dim master never listed (an orphan FK), graph
traversals through that dim silently under-cover (the 'centers 61/453' class).

For each dim D: find the LARGEST fact whose materialized table carries D's primary key
AND D's label column, then INSERT the orphan keys (present in the fact, absent from D)
using D's OWN uid/label formula (parsed from gen.sql) so the synthesized uid matches
exactly what a real member would get. Data-agnostic: keys + row-counts + the dim's own
transform. Returns a per-dim report.
"""
from __future__ import annotations

import re
import psycopg

from adaptive_kg.materialize.incremental import _gen_select, _snake


def _dim_formula(gen_sql: str, dim_table: str):
    """(entity_label_for_uid, label/name column) parsed from the dim's transform."""
    sel = _gen_select(gen_sql, dim_table) or ""
    lab = re.search(r"sha256\(\('([^:']+):", sel)                 # uid prefix, e.g. 'Project'
    nm = re.search(r"COALESCE\(NULLIF\(\"(\w+)\"::text", sel)     # label source col
    return (lab.group(1) if lab else None), (nm.group(1) if nm else None)


def backfill_dims(dsn: str, schema: str, ont, gen_sql: str, src_schema: str,
                  *, dbname: str | None = None) -> list[dict]:
    kw = {"dbname": dbname} if dbname else {}
    report = []
    # DIMENSIONS ONLY: a dim is an entity that facts point TO (an edge.to_entity).
    # Facts (edge.from_entity, e.g. budget_vs_actual whose pk is a generic 'id') are
    # NEVER backfilled — that bug synthesized fact rows from another fact sharing 'id'.
    dim_names = {e.to_entity for e in ont.edges}
    with psycopg.connect(dsn, autocommit=True, **kw) as pg:
        def cols_of(tbl):
            return {r[0].lower() for r in pg.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_schema=%s "
                "AND table_name=%s", (schema, tbl)).fetchall()}
        def rows_of(tbl):
            return pg.execute(f'SELECT count(*) FROM "{schema}"."{tbl}"').fetchone()[0]

        for dim in ont.entities:
            if dim.name not in dim_names:      # facts are never dims — skip them
                continue
            pk = dim.primary_key
            dim_tbl = f"entity_{_snake(dim.name)}"
            label, name_col = _dim_formula(gen_sql, dim_tbl)
            if not (label and name_col and pk):
                continue
            # EVERY fact that points to this dim (an edge from->dim) carries its key —
            # union orphans across ALL of them for complete coverage, not just one fact.
            source_facts = {f"entity_{_snake(e.from_entity)}"
                            for e in ont.edges if e.to_entity == dim.name}
            before = rows_of(dim_tbl)
            lbl = f"COALESCE(NULLIF(b.\"{name_col}\"::text, ''), '{label}')"
            tier = "label_t1" in cols_of(dim_tbl)   # tier cols only exist after remask
            tcols = ", label_t1, label_t2" if tier else ""
            tvals = f", {lbl}, {lbl}" if tier else ""
            used = []
            for ft in sorted(source_facts):
                fc = cols_of(ft)
                if pk.lower() not in fc or name_col.lower() not in fc:
                    continue
                # synthesize orphan members with the dim's own uid/label formula
                pg.execute(f'''
                    INSERT INTO "{schema}"."{dim_tbl}" (uid, label, source_pk, "{pk}", "{name_col}"{tcols})
                    SELECT DISTINCT ON (b."{pk}")
                        encode(sha256(('{label}:' || (b."{pk}")::text)::bytea), 'hex'),
                        {lbl}, b."{pk}", b."{pk}", b."{name_col}"{tvals}
                    FROM "{schema}"."{ft}" b
                    WHERE b."{pk}" IS NOT NULL
                      AND NOT EXISTS (SELECT 1 FROM "{schema}"."{dim_tbl}" d
                                      WHERE d."{pk}"::text = b."{pk}"::text)
                    ORDER BY b."{pk}"
                ''')
                used.append(ft)
            after = rows_of(dim_tbl)
            report.append({"dim": dim_tbl, "from_facts": used,
                           "added": after - before, "before": before, "after": after})
    return report
