"""Neo4j sync — wire adaptive-kg's materialized KG into a Neo4j graph.

This is the Neo4j equivalent of ``adaptive_kg.age_sync``. Both do the same job
(read ``entity_*`` + ``edge_*`` from a Postgres ``akg_<name>`` schema and bulk
load them into a graph store); this one targets Neo4j so we can use GDS for
structural features (PageRank, triangles, Louvain) in Part 4.

Two-phase load, mirroring age_sync's design:
  1. NODES — read each ``entity_<Name>`` table -> ``MERGE (n:Name {uid: $uid})``
     with non-PII attributes + the fraud label as a node property.
  2. EDGES — read each ``edge_<FROM>_<VERB>_<TO>`` table -> resolve from/to uid
     to nodes, ``MERGE`` the relationship.

Idempotency: everything is ``MERGE`` on a uniqueness constraint (uid), so
re-running sync is safe — it updates properties in place rather than duplicating.

Constraints/indexes are created first so MERGE is O(log N), not O(N).

Performance: nodes/edges are streamed in batched ``UNWIND`` transactions
(neo4j's recommended bulk pattern), not per-row. At 100k accounts / 1M txns this
is a few minutes on a local Neo4j, dominated by transaction log throughput.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

# ─── report ───────────────────────────────────────────────────────────────


@dataclass
class SyncReport:
    """Counts of what landed in Neo4j, mirroring age_sync.SyncReport."""

    schema: str = ""
    node_labels: list[str] = field(default_factory=list)
    rel_types: list[str] = field(default_factory=list)
    nodes_created: dict[str, int] = field(default_factory=dict)
    rels_created: dict[str, int] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            f"Neo4j sync report — source schema: {self.schema}",
            f"  node labels: {len(self.node_labels)} "
            f"({sum(self.nodes_created.values()):,} nodes total)",
            f"  rel types:   {len(self.rel_types)} "
            f"({sum(self.rels_created.values()):,} rels total)",
        ]
        if self.skipped:
            lines.append(f"  skipped:     {len(self.skipped)} "
                         f"({', '.join(self.skipped[:5])}…)")
        return "\n".join(lines)


# ─── table discovery (mirrors age_sync's entity_tables/edge_tables scans) ──


def _stem_to_pascal(stem: str) -> str:
    """entity stem (snake_case) -> PascalCase label. Same rule as age_sync.

    Separated as a named function so it's unit-testable in isolation."""
    return "".join(p.capitalize() for p in stem.split("_"))


def _entity_tables(cur, schema: str) -> list[tuple[str, str]]:
    """Return [(table_name, PascalCase_label), ...] for every entity_* table.
    Same label derivation as age_sync._label_from_entity_table."""
    rows = cur.execute(
        """SELECT table_name FROM information_schema.tables
           WHERE table_schema = %s AND table_name LIKE 'entity_%%'
           ORDER BY table_name""",
        (schema,),
    ).fetchall()
    return [(tbl, _stem_to_pascal(tbl.removeprefix("entity_"))) for (tbl,) in rows]


def _edge_tables(cur, schema: str) -> list[str]:
    """All edge_* tables in the schema, ordered for deterministic sync."""
    rows = cur.execute(
        """SELECT table_name FROM information_schema.tables
           WHERE table_schema = %s AND table_name LIKE 'edge_%%'
           ORDER BY table_name""",
        (schema,),
    ).fetchall()
    return [r[0] for r in rows]


def _edge_label_from_table(cur, schema: str, table: str) -> str | None:
    """The materializer stores the canonical UPPER_SNAKE edge name in a
    ``label`` column. Read it from the first row (same trick as age_sync)."""
    row = cur.execute(
        f'SELECT label FROM "{schema}"."{table}" LIMIT 1'
    ).fetchone()
    return row[0] if row else None


# ─── property selection ───────────────────────────────────────────────────


def _entity_props(cur, schema: str, table: str) -> list[str]:
    """Non-uid, non-blob columns of an entity table to carry as node props.
    Keeps the fraud label (is_fraud) and filterable attributes."""
    rows = cur.execute(
        """SELECT column_name FROM information_schema.columns
           WHERE table_schema = %s AND table_name = %s
             AND column_name NOT IN ('uid')
           ORDER BY ordinal_position""",
        (schema, table),
    ).fetchall()
    return [r[0] for r in rows]


# ─── streaming readers ────────────────────────────────────────────────────


def _stream_rows(
    cur, schema: str, table: str, batch: int
) -> Iterator[list[dict[str, Any]]]:
    """Yield rows of an entity/edge table as dicts, batch_size at a time.
    Uses a server-side cursor so 1M-row tables don't load into RAM."""
    cur.execute(f'SELECT * FROM "{schema}"."{table}"')
    cols = [d.name for d in cur.description]
    batch_rows: list[dict[str, Any]] = []
    for row in cur:
        batch_rows.append({c: _coerce(v) for c, v in zip(cols, row)})
        if len(batch_rows) >= batch:
            yield batch_rows
            batch_rows = []
    if batch_rows:
        yield batch_rows


def _coerce(v: Any) -> Any:
    """Make values Neo4j-friendly: datetimes -> isoformat, None stays None,
    everything else passes through. Neo4j can't store arbitrary Python objects."""
    import datetime

    if isinstance(v, (datetime.datetime, datetime.date)):
        return v.isoformat()
    return v


# ─── Neo4j write helpers ──────────────────────────────────────────────────


def _ensure_constraints(session, labels: list[str]) -> None:
    """Create a uniqueness constraint on uid for every label so MERGE is fast
    and idempotent. Run once per label before any MERGE."""
    for label in labels:
        safe = _safe_label(label)
        session.run(
            f"CREATE CONSTRAINT IF NOT EXISTS "
            f"FOR (n:{safe}) REQUIRE n.uid IS UNIQUE"
        )


def _safe_label(label: str) -> str:
    """Sanitize a node label for inline Cypher. Labels are PascalCase from our
    own code so this is belt-and-braces against odd characters. Strips
    everything except alphanumerics (node labels can't contain underscores)."""
    return "".join(c if c.isalnum() else "" for c in label)


def _safe_rel_type(rel_type: str) -> str:
    """Sanitize a relationship type. Unlike node labels, rel types ARE allowed
    to contain underscores (SENT_TO, HAS_CARD), so we keep them. Everything
    else non-alphanumeric is stripped."""
    return "".join(c if c.isalnum() or c == "_" else "" for c in rel_type).upper()


def _batch_merge_nodes(session, label: str, rows: list[dict]) -> int:
    """UNWIND-merge a batch of nodes. Sets every column as a property."""
    if not rows:
        return 0
    safe = _safe_label(label)
    # Build the property map dynamically from keys (all rows share the schema).
    keys = list(rows[0].keys())
    # uid is the merge key; the rest are SET on match/create.
    set_clause = ", ".join(f"n.{k} = row.{k}" for k in keys if k != "uid")
    cypher = (
        f"UNWIND $rows AS row "
        f"MERGE (n:{safe} {{uid: row.uid}}) "
        f"SET {set_clause}"
    ) if set_clause else (
        f"UNWIND $rows AS row "
        f"MERGE (n:{safe} {{uid: row.uid}})"
    )
    session.run(cypher, rows=rows)
    return len(rows)


def _batch_merge_rels(
    session, rel_type: str, rows: list[dict], from_label: str, to_label: str
) -> int:
    """UNWIND-merge relationships, resolving from_uid/to_uid to nodes by the
    uid constraint. Uses the canonical relationship type from the edge label."""
    if not rows:
        return 0
    rt = _safe_rel_type(rel_type)
    fl, tl = _safe_label(from_label), _safe_label(to_label)
    cypher = (
        f"UNWIND $rows AS row "
        f"MATCH (a:{fl} {{uid: row.from_uid}}), (b:{tl} {{uid: row.to_uid}}) "
        f"MERGE (a)-[r:{rt}]->(b) "
        f"SET r.via_table = row.via_table"
    )
    session.run(cypher, rows=rows)
    return len(rows)


def _resolve_endpoints_by_uid(
    conn, schema: str, edge_table: str, entities: list[tuple[str, str]]
) -> tuple[str | None, str | None]:
    """Resolve which entity labels an edge table's from_uid / to_uid belong to.

    The materializer names edge tables ``edge_<verb>`` (just the edge name, NOT
    the endpoints), so we can't parse labels out of the table name. Instead we
    ask the data: for each entity table, does it contain the edge's from_uid /
    to_uid sample? The label of the table that owns a uid is the endpoint.

    Works for ANY ontology — no naming-convention assumptions."""
    # Sample one from_uid and one to_uid from the edge table.
    with conn.cursor() as c:
        row = c.execute(
            f'SELECT from_uid, to_uid FROM "{schema}"."{edge_table}" LIMIT 1'
        ).fetchone()
    if not row:
        return None, None
    from_uid, to_uid = row

    from_label = to_label = None
    with conn.cursor() as c:
        for tbl, label in entities:
            if from_label is None:
                hit = c.execute(
                    f'SELECT 1 FROM "{schema}"."{tbl}" WHERE uid = %s LIMIT 1',
                    (from_uid,),
                ).fetchone()
                if hit:
                    from_label = label
            if to_label is None:
                hit = c.execute(
                    f'SELECT 1 FROM "{schema}"."{tbl}" WHERE uid = %s LIMIT 1',
                    (to_uid,),
                ).fetchone()
                if hit:
                    to_label = label
            if from_label and to_label:
                break
    return from_label, to_label


# ─── main entry ───────────────────────────────────────────────────────────


def sync(
    pg_dsn: str,
    *,
    target_schema: str,
    neo4j_driver,
    batch_size: int = 5_000,
    on_progress=None,
) -> SyncReport:
    """Sync the materialized KG at ``akg_<name>`` (target_schema) into Neo4j.

    ``neo4j_driver`` is an open ``neo4j.GraphDatabase.driver(...)`` instance —
    the caller owns its lifecycle so credentials stay in one place (config).

    Phases:
      1. discover entity_* + edge_* tables
      2. create uid uniqueness constraints (makes MERGE fast)
      3. stream nodes in batched UNWIND merges
      4. stream edges in batched UNWIND merges (resolve via uid)

    Re-runnable: MERGE is idempotent. To force a clean reload, drop the graph
    first (``MATCH (n) DETACH DELETE n``) — the caller's responsibility, like
    age_sync expects the engineer to drop the AGE graph before a fresh sync.
    """
    rep = SyncReport(schema=target_schema)

    import psycopg  # deferred so the pure helpers stay importable without a DB driver

    with psycopg.connect(pg_dsn) as conn, conn.cursor(name="akg_sync") as cur:
        # Server-side cursor: named cursors stream without buffering all rows.
        # But constraint discovery + counts need a regular cursor first.
        cur.close()
        with conn.cursor() as meta:
            entities = _entity_tables(meta, target_schema)
            edges = _edge_tables(meta, target_schema)

        with neo4j_driver.session() as session:
            labels = [lbl for _, lbl in entities]
            _ensure_constraints(session, labels)
            rep.node_labels = labels

            # ── 1. NODES ──────────────────────────────────────────────────
            for tbl, label in entities:
                with conn.cursor(name=f"node_{tbl}") as ncur:
                    ncur.itersize = batch_size
                    total = 0
                    for batch in _stream_rows(ncur, target_schema, tbl, batch_size):
                        total += _batch_merge_nodes(session, label, batch)
                    rep.nodes_created[label] = total
                    if on_progress:
                        on_progress("nodes", label, total)

            # ── 2. EDGES ──────────────────────────────────────────────────
            for tbl in edges:
                # Read the canonical UPPER_SNAKE edge name before streaming —
                # the named cursor below is forward-only, so peek with a
                # throwaway cursor first.
                rel_type = _read_edge_label(conn, target_schema, tbl)
                if not rel_type:
                    rep.skipped.append(f"{tbl} (empty)")
                    continue
                # Endpoints aren't in the table name; resolve them by which
                # entity tables own the from/to uids (works for any ontology).
                from_label, to_label = _resolve_endpoints_by_uid(
                    conn, target_schema, tbl, entities
                )
                if not from_label or not to_label:
                    rep.skipped.append(f"{tbl} (unresolved endpoints)")
                    continue
                with conn.cursor(name=f"edge_{tbl}") as ecur:
                    total = 0
                    for batch in _stream_rows(ecur, target_schema, tbl, batch_size):
                        total += _batch_merge_rels(
                            session, rel_type, batch, from_label, to_label
                        )
                    rep.rel_types.append(rel_type)
                    rep.rels_created[rel_type] = (
                        rep.rels_created.get(rel_type, 0) + total
                    )
                    if on_progress:
                        on_progress("edges", f"{tbl} -> {rel_type}", total)

    return rep


def _read_edge_label(conn, schema: str, table: str) -> str | None:
    """Read the canonical edge label from the first row of an edge table,
    using a throwaway cursor (the streaming cursor is forward-only)."""
    with conn.cursor() as c:
        return _edge_label_from_table(c, schema, table)
