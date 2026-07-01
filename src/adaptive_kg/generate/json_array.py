"""Flatten JSON ARRAYS into child entity tables + an edge to the parent.

`json_flatten` turns a blob's scalar leaves into columns, but a blob also holds
ARRAYS of objects — `profile_info.education = [{course, qualification, status},
…]`, `work_experiences = [{…}, …]`. A person HAS MANY of these, so they can't be
columns (one person, many rows). The correct model is the JSON analog of a
one-to-many table the schema never had: one CHILD ENTITY row per array element +
a `parent → child` edge.

Data-agnostic: discover each array's element fields from the rows (sampled,
fill-filtered), then `jsonb_array_elements(... ) WITH ORDINALITY` unnests it into
`entity_<parent>_<key>` (stable uid = hash(parent_pk:index)), and the edge joins
the child's `parent_pk` back to `entity_<parent>.source_pk`. Nothing is invented —
the child rows ARE the array elements.
"""
from __future__ import annotations

import re

import psycopg


def _ident(name: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
    return '"' + (s or "field") + '"'


def _snake(name: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
    return s or "field"


def _lit(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


def _pascal(name: str) -> str:
    return "".join(w.capitalize() for w in re.split(r"[^a-z0-9]+", name.lower()) if w) or "Item"


def discover_array_children(dsn: str, source_table: str, json_cols: list[str], *,
                            min_count: int = 50, max_fields: int = 30) -> list[dict]:
    """[{"jc","key","fields":[...] }] — array-of-object keys worth materializing,
    with their populated scalar element fields. Empty list on any error."""
    short = source_table.split(".")[-1]
    out: list[dict] = []
    try:
        pg = psycopg.connect(dsn)
    except Exception:
        return out
    try:
        for jc in json_cols:
            try:
                rows = pg.execute(f'''
                    SELECT top_key, leaf_key, count(*) n FROM "{short}" p,
                      LATERAL jsonb_each(p."{jc}"::jsonb) t(top_key, top_val),
                      LATERAL jsonb_array_elements(
                        CASE WHEN jsonb_typeof(top_val)='array' THEN top_val ELSE '[]'::jsonb END) e(item),
                      LATERAL jsonb_each_text(
                        CASE WHEN jsonb_typeof(item)='object' THEN item ELSE '{{}}'::jsonb END) f(leaf_key, leaf_val)
                    WHERE leaf_val IS NOT NULL AND leaf_val <> ''
                    GROUP BY 1,2 HAVING count(*) > {min_count}
                    ORDER BY 1, 3 DESC''').fetchall()
            except Exception:
                continue
            by_key: dict[str, list[str]] = {}
            for top_key, leaf_key, _n in rows:
                fields = by_key.setdefault(str(top_key), [])
                if len(fields) < max_fields and str(leaf_key) not in fields:
                    fields.append(str(leaf_key))
            for key, fields in by_key.items():
                if fields:
                    out.append({"jc": jc, "key": key, "fields": fields})
    finally:
        pg.close()
    return out


def array_child_statements(parent_entity: str, parent_snake: str, primary_key: str,
                           source_short: str, fdw_schema: str, target_schema: str,
                           spec: dict) -> list[str]:
    """SQL to build one array child table + its parent→child edge."""
    jc, key, fields = spec["jc"], spec["key"], spec["fields"]
    child_name = f"{_pascal(parent_entity)}{_pascal(key)}"          # PersonEducation
    child_snake = f"{parent_snake}_{_snake(key)}"                   # person_education
    child_tbl = f"entity_{child_snake}"
    edge_tbl = f"edge_{parent_snake}_has_{_snake(key)}"
    arr = f'p.{_ident(jc)}::jsonb->{_lit(key)}'
    label_field = next((f for f in fields if _snake(f) in
                        ("name", "title", "course", "qualification", "role", "company")), fields[0])

    used = {"uid", "parent_pk", "label", "element_index"}
    col_exprs = []
    for f in fields:
        alias = _snake(f)
        if alias in used:
            alias = f"f_{alias}"
        if alias in used:
            continue
        used.add(alias)
        col_exprs.append(f'(elem.val->>{_lit(f)}) AS {_ident(alias)}')

    child_sql = (
        f"DROP TABLE IF EXISTS {target_schema}.{child_tbl} CASCADE;\n"
        f"CREATE TABLE {target_schema}.{child_tbl} AS\n"
        f"SELECT\n"
        f"    encode(sha256(({_lit(child_name + ':')} || p.{_ident(primary_key)}::text || ':' "
        f"|| elem.idx::text)::bytea), 'hex') AS uid,\n"
        f"    p.{_ident(primary_key)} AS parent_pk,\n"
        f"    COALESCE(NULLIF(elem.val->>{_lit(label_field)}, ''), {_lit(child_name)}) AS label,\n"
        + "".join(f"    {e},\n" for e in col_exprs) +
        f"    elem.idx AS element_index\n"
        f"FROM {fdw_schema}.{_ident(source_short)} p,\n"
        f"  LATERAL jsonb_array_elements({arr}) WITH ORDINALITY elem(val, idx)\n"
        f"WHERE jsonb_typeof({arr}) = 'array';")
    idx_sql = (f"CREATE INDEX {child_tbl}_parent_idx "
               f"ON {target_schema}.{child_tbl} (parent_pk);")
    edge_sql = (
        f"DROP TABLE IF EXISTS {target_schema}.{edge_tbl} CASCADE;\n"
        f"CREATE TABLE {target_schema}.{edge_tbl} AS\n"
        f"SELECT DISTINCT f.uid AS from_uid, c.uid AS to_uid, "
        f"{_lit('HAS_' + _snake(key).upper())}::text AS label\n"
        f"FROM {target_schema}.{child_tbl} c\n"
        f"JOIN {target_schema}.entity_{parent_snake} f "
        f"ON f.source_pk::text = c.parent_pk::text;\n"
        f"CREATE INDEX {edge_tbl}_from_idx ON {target_schema}.{edge_tbl} (from_uid);\n"
        f"CREATE INDEX {edge_tbl}_to_idx ON {target_schema}.{edge_tbl} (to_uid);")
    return [child_sql, idx_sql, edge_sql]
