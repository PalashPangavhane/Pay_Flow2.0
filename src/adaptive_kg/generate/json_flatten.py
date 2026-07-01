"""Data-agnostic JSON flattening.

App databases often store the REAL data inside json blobs while the structured columns
sit empty — e.g. `profiles.profile_info` holds `personal.dob`, `personal.gender`,
`others.monthly_household_income`, … while the `dob`/`gender`/`address` columns are 100%
NULL. The pipeline otherwise drops json columns, so all of that is invisible to the
chatbot.

This discovers the SCALAR-LEAF keys inside a populated json column (sampled, fill-rate
filtered) and returns SELECT items that EXTRACT them as real, queryable columns. Pure
data — it reads the actual JSON to learn its shape; no key names are hardcoded.

Shape handled: top-level scalars (`col->>'k'`) and one level of nesting under
object-valued keys (`col->'k'->>'leaf'`). Arrays (e.g. an education list) are left for a
future pass — flattening them needs unnest semantics.
"""
from __future__ import annotations

import re

import psycopg


def _ident(name: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
    return '"' + (s or "field") + '"'


def _lit(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


def flatten_select(dsn: str, source_table: str, json_cols: list[str], *,
                   reserved: set | None = None,
                   min_fill: float = 0.05, max_fields: int = 60) -> list[tuple[str, str]]:
    """[(alias, select_item_sql)] for the scalar leaves worth materializing. The select
    item reads from the FDW-visible source column (same name) at materialize time.
    `reserved` = column names already in the entity (uid/label/source_pk/structured
    cols) — a JSON leaf named 'id' must NOT collide with the pk column."""
    short = source_table.split(".")[-1]
    out: list[tuple[str, str]] = []
    used: set[str] = {str(r).lower() for r in (reserved or set())}
    with psycopg.connect(dsn) as pg:
        tot = pg.execute(f'SELECT count(*) FROM "{short}"').fetchone()[0] or 0
        if not tot:
            return out
        floor = tot * min_fill
        for jc in json_cols:
            try:
                # nested leaves under object-valued top keys, by fill count
                rows = pg.execute(f'''
                    SELECT top_k, leaf_k, count(*) n FROM "{short}" p,
                      LATERAL jsonb_each(p."{jc}"::jsonb) e(top_k, top_v),
                      LATERAL jsonb_each_text(
                        CASE WHEN jsonb_typeof(top_v)='object' THEN top_v ELSE '{{}}'::jsonb END
                      ) l(leaf_k, leaf_v)
                    WHERE p."{jc}" IS NOT NULL AND leaf_v IS NOT NULL AND leaf_v <> ''
                    GROUP BY 1,2 HAVING count(*) > {floor}
                    ORDER BY 3 DESC LIMIT {max_fields}''').fetchall()
            except Exception:
                continue
            for top_k, leaf_k, _n in rows:
                # prefer the leaf name alone (dob, gender); prefix the top on collision
                base = re.sub(r"[^a-z0-9_]+", "_", str(leaf_k).lower()).strip("_") or "f"
                alias = base if base not in used else f"{re.sub(r'[^a-z0-9_]+','_',str(top_k).lower()).strip('_')}_{base}"
                if alias in used:
                    continue
                used.add(alias)
                expr = (f'("{jc}"::jsonb->{_lit(top_k)}->>{_lit(leaf_k)}) AS {_ident(alias)}')
                out.append((alias, expr))
    return out
