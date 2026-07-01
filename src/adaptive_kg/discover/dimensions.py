"""Conformed-dimension detection + synthesis for denormalized (BI) sources.

Some sources are flat reporting exports: a handful of wide fact tables that
repeat their dimensions as columns (`project_id`, `funder_id`, `category_id` in
every table) instead of referencing dimension tables. There are no foreign keys,
so the FK/heuristic join detector finds nothing and the KG comes out edge-less.

This module reconstructs the missing dimension tables IN THE STAGING DB. Once a
real `project` table (PK `project_id`) exists, the flat schema becomes a star
schema and the EXISTING pipeline (join detection -> augment_edges -> propose ->
materialize) handles it unchanged. So this is purely additive: one detector, no
downstream changes.

Fully name-agnostic — it triggers on statistical structure (a key-shaped column
repeated across N tables with overlapping values), so it works on any flat
export and does nothing on a relational DB that already has its dimension tables
(such a column is already a PK there -> skipped).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import psycopg

# A dimension key looks like <base>_<suffix>. Paired label columns carry the name.
_KEY_RE = re.compile(r"^(?P<base>.+?)_(id|code|key)$", re.IGNORECASE)
_LABEL_SUFFIXES = ("name", "title", "desc", "description", "label")

# Audit/structural columns never seed a dimension.
_SKIP = {"id", "uid", "source_pk", "created_at", "updated_at", "deleted_at"}


@dataclass
class Dim:
    base: str                       # synthesized table name, e.g. "project"
    key_col: str                    # e.g. "project_id"
    label_col: str | None           # e.g. "project_name" (or None)
    source_tables: list[str] = field(default_factory=list)  # short names having key_col
    n_distinct: int = 0


def detect_conformed_dimensions(profile: dict, *, min_tables: int = 3,
                                card_ratio: float = 0.5) -> list[Dim]:
    """Profile-only detection (no DB). Returns dimension candidates.

    A candidate is a `<base>_(id|code|key)` column that:
      - appears in >= min_tables tables (by exact name),
      - is NOT already a primary key in any table (else a real dim exists),
      - is dimension-shaped: its distinct count is well below the fact row counts
        (card_ratio), i.e. a key that repeats, not a per-row identifier.
    The value-overlap gate (confirming it's the SAME dimension across tables) is
    applied later in synthesize(), which has the DB connection.
    """
    tables = profile.get("tables", [])
    # key column name -> list[(short_table, col_dict, row_count)]
    by_key: dict[str, list[tuple[str, dict, int]]] = {}
    pk_cols: set[str] = set()
    for t in tables:
        short = t.get("table") or t["name"].split(".")[-1]
        rc = t.get("row_count") or 0
        for c in t["columns"]:
            name = c["name"]
            if c.get("is_pk"):
                pk_cols.add(name.lower())
            m = _KEY_RE.match(name)
            if not m or name.lower() in _SKIP or len(m.group("base")) < 3:
                continue
            by_key.setdefault(name, []).append((short, c, rc))

    dims: list[Dim] = []
    for key, occ in by_key.items():
        if len(occ) < min_tables:
            continue
        if key.lower() in pk_cols:           # already a real dimension's PK
            continue
        base = _KEY_RE.match(key).group("base")
        # dimension-shaped: distinct count << biggest fact it lives in
        max_rows = max(rc for _, _, rc in occ) or 1
        n_distinct = max(int(c.get("n_distinct") or 0) for _, c, _ in occ)
        if n_distinct < 2:
            continue
        if n_distinct > card_ratio * max_rows:   # too unique -> a fact key, not a dim
            continue
        src = [s for s, _, _ in occ]
        label = _find_label(base, tables, src)
        dims.append(Dim(base=base, key_col=key, label_col=label,
                        source_tables=sorted(set(src)), n_distinct=n_distinct))
    return sorted(dims, key=lambda d: (-len(d.source_tables), d.base))


def _find_label(base: str, tables: list[dict], src_tables: list[str]) -> str | None:
    """First <base>_<labelsuffix> column found in any source table."""
    src = set(src_tables)
    for t in tables:
        short = t.get("table") or t["name"].split(".")[-1]
        if short not in src:
            continue
        names = {c["name"].lower(): c["name"] for c in t["columns"]}
        for suf in _LABEL_SUFFIXES:
            cand = f"{base}_{suf}".lower()
            if cand in names:
                return names[cand]
    return None


def _distinct_overlap(cur, schema: str, tbl_a: str, tbl_b: str, col: str) -> float:
    """Jaccard-ish: |A∩B| / min(|A|,|B|) over distinct non-null values. 0 on error."""
    def distinct(tbl):
        cur.execute(f'SELECT COUNT(DISTINCT "{col}") FROM "{schema}"."{tbl}" '
                    f'WHERE "{col}" IS NOT NULL AND "{col}"::text <> \'\'')
        return cur.fetchone()[0] or 0
    try:
        a, b = distinct(tbl_a), distinct(tbl_b)
        if not a or not b:
            return 0.0
        cur.execute(
            f'SELECT COUNT(*) FROM ('
            f'  SELECT DISTINCT "{col}" FROM "{schema}"."{tbl_a}" WHERE "{col}" IS NOT NULL '
            f'  INTERSECT '
            f'  SELECT DISTINCT "{col}" FROM "{schema}"."{tbl_b}" WHERE "{col}" IS NOT NULL'
            f') i')
        inter = cur.fetchone()[0] or 0
        return inter / min(a, b)
    except Exception:
        return 0.0


def synthesize(dsn: str, dims: list[Dim], *, schema: str = "public",
               min_overlap: float = 0.3) -> list[dict]:
    """Create a real dimension table per detected dim in the staging DB.

    Gate: at least one pair of source tables must share >= min_overlap of their
    distinct key values (confirms it's the SAME dimension, not coincidental
    same-named columns). Skips if a table of that name already exists.

    Each synthesized table: SELECT DISTINCT key (+ MAX(label) per key, tolerating
    dirty duplicate labels), with a PRIMARY KEY on the key — so the existing join
    detector links the facts to it on the next `discover`.
    """
    out: list[dict] = []
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        existing = _existing_tables(cur, schema)
        for d in dims:
            if d.base.lower() in existing:
                out.append({"dim": d.base, "status": "skipped: table exists"})
                continue
            srcs = d.source_tables
            # value-overlap gate over the two largest source tables
            ov = 0.0
            if len(srcs) >= 2:
                ov = max(_distinct_overlap(cur, schema, srcs[i], srcs[j], d.key_col)
                         for i in range(len(srcs)) for j in range(i + 1, len(srcs)))
            if len(srcs) >= 2 and ov < min_overlap:
                out.append({"dim": d.base, "status": f"skipped: low value-overlap ({ov:.2f})"})
                continue

            # Build the UNION ALL: each source contributes (key[, label]); a source
            # missing the label column contributes NULL so the UNION stays aligned.
            sel = []
            for s in srcs:
                cols = _columns(cur, schema, s)
                lbl = (f'"{d.label_col}"' if (d.label_col and d.label_col.lower() in cols)
                       else "NULL::text")
                sel.append(f'SELECT "{d.key_col}" AS k, {lbl} AS lbl '
                           f'FROM "{schema}"."{s}" WHERE "{d.key_col}" IS NOT NULL '
                           f'AND "{d.key_col}"::text <> \'\'')
            union = " UNION ALL ".join(sel)
            label_ddl = f', MAX(lbl) AS "{d.label_col}"' if d.label_col else ""
            cur.execute(f'DROP TABLE IF EXISTS "{schema}"."{d.base}" CASCADE')
            cur.execute(
                f'CREATE TABLE "{schema}"."{d.base}" AS '
                f'SELECT k AS "{d.key_col}"{label_ddl} FROM ({union}) u GROUP BY k')
            cur.execute(f'ALTER TABLE "{schema}"."{d.base}" '
                        f'ADD PRIMARY KEY ("{d.key_col}")')
            cur.execute(f'SELECT COUNT(*) FROM "{schema}"."{d.base}"')
            n = cur.fetchone()[0]
            out.append({"dim": d.base, "status": "created", "rows": n,
                        "key": d.key_col, "label": d.label_col,
                        "from": srcs, "overlap": round(ov, 2)})
    return out


def _existing_tables(cur, schema: str) -> set[str]:
    cur.execute("SELECT table_name FROM information_schema.tables "
                "WHERE table_schema=%s", (schema,))
    return {r[0].lower() for r in cur.fetchall()}


def _columns(cur, schema: str, table: str) -> set[str]:
    cur.execute("SELECT column_name FROM information_schema.columns "
                "WHERE table_schema=%s AND table_name=%s", (schema, table))
    return {r[0].lower() for r in cur.fetchall()}
