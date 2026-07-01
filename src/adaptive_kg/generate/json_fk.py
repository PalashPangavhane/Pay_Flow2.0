"""Discover foreign-key edges hidden inside JSON blobs — NAME-PRIOR + VALUE-CONFIRMED.

After `json_flatten` extracts a blob's scalar leaves as columns, some leaves are
REAL foreign keys (a config blob's `department_id`, an event payload's `order_id`)
that no name-based detector saw — they never existed as source columns, so
`join_graph`/`propose` never had a chance to relate them. Without these the graph
is missing real relationships and answers that traverse them are wrong. This
recovers them.

WHY NOT PURE VALUE-MATCH: scanning a leaf against every entity key and taking the
best overlap is unreliable for integer ids — `yob` (a birth YEAR) lands inside a
lookup table's id range and "matches" at 100% (false positive), while a genuine FK
like `profile_id` ALSO overlaps other large tables' id ranges and gets rejected by
a margin test (false negative). Overlap alone cannot separate a real FK from
integer coincidence (verified on magicbus).

So we use the SAME discipline as the value-driven join detector: a NAME PRIOR then
VALUE CONFIRMATION. A leaf is considered only if it is named like an FK to an
existing entity (`<base>_id` → entity whose table name-matches `<base>`); then its
values must actually resolve to that entity's key. `yob` matches no entity name →
ignored. `candidate_id` → "candidate" → no entity (the table is excluded) →
ignored (resolves once that table is included). `dept_id` → Department, values
confirm → edge. The name says WHERE to look; the data says WHETHER it's real.
"""
from __future__ import annotations

import re

import psycopg

from adaptive_kg.discover.join_graph import (
    _GOOD, _domain_prefixes, _index_keys, _plural, _singular)


def _bare(select_item: str) -> str:
    """The flattener yields `(<expr>) AS "alias"`; strip the alias to reuse the
    expression as a value source in a sub-select."""
    return re.sub(r'\s+AS\s+"[^"]+"\s*$', "", select_item).strip()


def _rate(cur, from_short: str, expr: str, to_short: str, to_pk: str) -> float | None:
    try:
        cur.execute(
            f'SELECT count(k."{to_pk}"), count(*) FROM '
            f'(SELECT DISTINCT {expr} AS v FROM "{from_short}" '
            f"   WHERE {expr} IS NOT NULL AND ({expr})::text <> '' LIMIT 3000) r "
            f'LEFT JOIN "{to_short}" k ON k."{to_pk}"::text = r.v::text')
        matched, total = cur.fetchone()
        return (matched / total) if total else 0.0
    except Exception:
        return None


def discover_json_fk_edges(dsn: str, from_entity: str, source_table: str,
                           json_items: list[tuple[str, str]], entities,
                           all_tables: list[dict] | None = None) -> list[dict]:
    """Return the flattened leaves that are real FKs: [{"alias","to_entity",
    "to_pk","rate"}]. A leaf qualifies only when its NAME points at an entity
    (`<base>_id`) AND its values resolve to that entity's key (>= _GOOD)."""
    # entity lookup by the same name-forms join_graph uses (singular/plural,
    # domain-prefix-stripped) so `enrollment_id` reaches `cm_enrollments`.
    tbls = all_tables or [{"name": e.source_table} for e in entities]
    prefixes = _domain_prefixes(tbls)
    ent_index: dict[str, object] = {}
    for e in entities:
        if not e.primary_key:
            continue
        short = e.source_table.split(".")[-1]
        for key in _index_keys(short, prefixes):
            ent_index.setdefault(key, e)

    short_from = source_table.split(".")[-1]
    out: list[dict] = []
    try:
        pg = psycopg.connect(dsn)
    except Exception:
        return out
    try:
        pg.execute("SET search_path TO public")
        cur = pg.cursor()
        for alias, item in json_items:
            low = alias.lower()
            if not low.endswith("_id"):        # FK leaves are named like FKs
                continue
            base = low[:-3]
            te = (ent_index.get(base) or ent_index.get(_singular(base))
                  or ent_index.get(_plural(base)))
            if te is None or te.name == from_entity:   # no named target / self
                continue
            r = _rate(cur, short_from, _bare(item),
                      te.source_table.split(".")[-1], te.primary_key)
            if r is not None and r >= _GOOD:           # value CONFIRMS the name
                out.append({"alias": alias, "to_entity": te.name,
                            "to_pk": te.primary_key, "rate": round(r, 3)})
    finally:
        pg.close()
    return out
