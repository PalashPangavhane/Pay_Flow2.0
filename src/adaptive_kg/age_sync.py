"""AGE sync — wire entity_* + edge_* tables into an Apache AGE graph.

kgbot's T3 graph tunnel issues Cypher queries against an AGE graph named
`<db_name>`. Without an AGE graph the tunnel returns an empty Subgraph
(per kgbot/endpoints/postgres.py:121-122), so multi-hop graph queries
return nothing. This module bridges the gap.

The bulk insert path uses `INSERT INTO graph_name."Label" (properties)
SELECT ag_catalog.agtype_build_map(...) FROM source` rather than per-row
Cypher, which is the only practical pattern at the scale of a real KG
(magicbus_v72 has 36M+ entity rows + 13M+ edge rows).

WARNING: full sync on magicbus-scale data can take 30+ min. Use --labels-only
for a quick scaffold (graph + vlabels + elabels with no rows), then run
bulk sync separately when you actually need graph queries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from adaptive_kg.freshness import _swap_db  # reuse DSN-rewriting helper


@dataclass
class SyncReport:
    graph_name: str
    vlabels_created: list[str] = field(default_factory=list)
    elabels_created: list[str] = field(default_factory=list)
    vertices_copied: dict[str, int] = field(default_factory=dict)
    edges_copied: dict[str, int] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            f"AGE sync report — graph: {self.graph_name}",
            f"  vlabels: {len(self.vlabels_created)} created "
            f"({sum(self.vertices_copied.values()):,} vertices total)",
            f"  elabels: {len(self.elabels_created)} created "
            f"({sum(self.edges_copied.values()):,} edges total)",
        ]
        if self.skipped:
            lines.append(f"  skipped: {len(self.skipped)} ({', '.join(self.skipped[:5])}…)")
        return "\n".join(lines)


def _ensure_extension(conn) -> None:
    conn.execute("CREATE EXTENSION IF NOT EXISTS age CASCADE")
    conn.execute("LOAD 'age'")
    conn.execute('SET search_path TO ag_catalog, "$user", public')


def _graph_exists(conn, graph_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM ag_catalog.ag_graph WHERE name = %s", (graph_name,)
    ).fetchone()
    return bool(row)


def _vlabel_exists(conn, graph_name: str, label: str) -> bool:
    row = conn.execute(
        """SELECT 1 FROM ag_catalog.ag_label l
           JOIN ag_catalog.ag_graph g ON g.graphid = l.graph
           WHERE g.name = %s AND l.name = %s AND l.kind = 'v'""",
        (graph_name, label),
    ).fetchone()
    return bool(row)


def _elabel_exists(conn, graph_name: str, label: str) -> bool:
    row = conn.execute(
        """SELECT 1 FROM ag_catalog.ag_label l
           JOIN ag_catalog.ag_graph g ON g.graphid = l.graph
           WHERE g.name = %s AND l.name = %s AND l.kind = 'e'""",
        (graph_name, label),
    ).fetchone()
    return bool(row)


def _label_from_entity_table(name: str) -> str:
    """`entity_person` -> `Person`; `entity_batch_assessment_subject` -> `BatchAssessmentSubject`."""
    stem = name.removeprefix("entity_")
    return "".join(p.capitalize() for p in stem.split("_"))


def _label_from_edge_table_row_label(conn, target_schema: str, table_name: str) -> str | None:
    """The materializer stores the edge name in a `label` column; read it from row 1
    so we use the original UPPER_SNAKE name (e.g. ENROLLED_IN) regardless of how
    the table name was slugified."""
    row = conn.execute(
        f'SELECT label FROM {target_schema}."{table_name}" LIMIT 1'
    ).fetchone()
    return row[0] if row else None


def sync(
    base_dsn: str,
    *,
    target_db: str,
    target_schema: str,
    graph_name: str,
    labels_only: bool = False,
    max_rows_per_label: int | None = None,
    on_progress=None,
) -> SyncReport:
    """Create AGE graph + labels and (optionally) bulk-copy rows.

    Performance: edges are inserted via a single UNLOGGED lookup table
    `uid → ag_id` built once after all vertices land. That converts the
    naive O(N²) properties->>'uid' scan into an indexed O(N) join, taking
    AGE sync from "never finishes" to ~10 min on a 13M-edge KG.

    `labels_only=True` creates graph + vlabels + elabels but skips the
    bulk vertex/edge copy. kgbot's 'graph exists' check passes; queries
    return empty. Use to unblock the contract on a large DB before
    committing to the full sync.

    `max_rows_per_label` caps the COPY per label for smoke testing.
    `on_progress(phase: str, label: str, count: int)` reports per-label completion.
    """
    import psycopg

    dsn = _swap_db(base_dsn, target_db)
    rep = SyncReport(graph_name=graph_name)

    with psycopg.connect(dsn, autocommit=True) as conn:
        _ensure_extension(conn)

        # ── 1. Graph ─────────────────────────────────────────────────────────
        if not _graph_exists(conn, graph_name):
            conn.execute("SELECT ag_catalog.create_graph(%s)", (graph_name,))

        # ── 2. Vertex labels + bulk insert ───────────────────────────────────
        entity_tables = [r[0] for r in conn.execute(
            """SELECT table_name FROM information_schema.tables
               WHERE table_schema=%s AND table_name LIKE 'entity_%%'
               ORDER BY table_name""", (target_schema,)).fetchall()]
        for et in entity_tables:
            label = _label_from_entity_table(et)
            if not _vlabel_exists(conn, graph_name, label):
                conn.execute("SELECT ag_catalog.create_vlabel(%s, %s)", (graph_name, label))
                rep.vlabels_created.append(label)
            if not labels_only:
                n = _bulk_copy_vertices(conn, graph_name, label,
                                        target_schema, et, max_rows_per_label)
                rep.vertices_copied[label] = n
                if on_progress:
                    on_progress("vertices", label, n)

        # ── 3. Build uid → ag_id lookup (key performance step) ───────────────
        if not labels_only:
            _build_uid_lookup(conn, graph_name)
            if on_progress:
                on_progress("lookup", "uid_index", 0)

        # ── 4. Edge labels + bulk insert (using the lookup) ──────────────────
        edge_tables = [r[0] for r in conn.execute(
            """SELECT table_name FROM information_schema.tables
               WHERE table_schema=%s AND table_name LIKE 'edge_%%'
               ORDER BY table_name""", (target_schema,)).fetchall()]
        for et in edge_tables:
            label = _label_from_edge_table_row_label(conn, target_schema, et)
            if not label:
                rep.skipped.append(f"{et} (empty)")
                continue
            if not _elabel_exists(conn, graph_name, label):
                conn.execute("SELECT ag_catalog.create_elabel(%s, %s)", (graph_name, label))
                rep.elabels_created.append(label)
            if not labels_only:
                n = _bulk_copy_edges_via_lookup(
                    conn, graph_name, label, target_schema, et, max_rows_per_label
                )
                rep.edges_copied[label] = rep.edges_copied.get(label, 0) + n
                if on_progress:
                    on_progress("edges", f"{et} → {label}", n)

        # ── 5. Drop lookup (pg_temp would auto-clean, but explicit is nicer) ─
        if not labels_only:
            conn.execute("DROP TABLE IF EXISTS akg_uid_lookup")

    return rep


def _build_uid_lookup(conn, graph_name: str) -> None:
    """Build a temp `(uid TEXT, ag_id graphid)` indexed lookup from the
    graph's _ag_label_vertex parent table. AGE's vertex tables inherit from
    `_ag_label_vertex`, so one SELECT pulls every label's vertices.

    AGE stores `properties` as `agtype`, which doesn't support PG's `->>'key'`
    JSON syntax. We cast `agtype → text → jsonb` and extract from there —
    agtype's text representation is JSON-compatible.

    UNLOGGED + pg_temp → no WAL writes, auto-dropped at connection close.
    """
    # AGE's `agtype` doesn't support PG's `->>'key'`. The `->` operator
    # accepts an agtype key on the right (e.g. `'"uid"'::agtype`) and returns
    # the value as agtype — its text form is the field value wrapped in
    # double-quotes for strings, which we strip with TRIM.
    conn.execute("DROP TABLE IF EXISTS akg_uid_lookup")
    conn.execute(f'''
        CREATE TEMP TABLE akg_uid_lookup AS
        SELECT
          trim('"' FROM (properties -> '"uid"'::ag_catalog.agtype)::text) AS uid,
          id AS ag_id
        FROM "{graph_name}"."_ag_label_vertex"
        WHERE properties IS NOT NULL
    ''')
    conn.execute("CREATE INDEX ON akg_uid_lookup (uid)")
    conn.execute("ANALYZE akg_uid_lookup")


def _bulk_copy_vertices(conn, graph_name: str, label: str,
                        target_schema: str, entity_table: str,
                        max_rows: int | None) -> int:
    """Idempotent vertex bulk insert. Skips if the label table is already
    non-empty (so re-running `sync` doesn't double-write). To force a
    rebuild, drop the graph first."""
    existing = conn.execute(
        f'SELECT count(*) FROM "{graph_name}"."{label}"'
    ).fetchone()[0]
    if existing > 0:
        return 0
    limit_clause = f" LIMIT {int(max_rows)}" if max_rows else ""
    sql = f'''
        INSERT INTO "{graph_name}"."{label}" (properties)
        SELECT ag_catalog.agtype_build_map('uid', uid, 'label', label)
          FROM {target_schema}."{entity_table}"
        {limit_clause}
    '''
    cur = conn.execute(sql)
    return cur.rowcount if cur.rowcount is not None else 0


def _bulk_copy_edges_via_lookup(conn, graph_name: str, label: str,
                                target_schema: str, edge_table: str,
                                max_rows: int | None) -> int:
    """Edge bulk insert using the pre-built `akg_uid_lookup` table.

    Two BTREE-indexed lookups (one per endpoint) replace the
    properties->>'uid' double scan that would otherwise be quadratic. With
    the lookup, 13M edges insert in ~5-10 min on this hardware.

    Multiple edge_* tables can share an elabel (e.g. several BELONGS_TO
    tables) — we keep inserting into the same label table for each. AGE has
    no unique constraint by default, so re-runs would double the rows; we
    rely on the engineer dropping the graph before a fresh sync.
    """
    limit_clause = f" LIMIT {int(max_rows)}" if max_rows else ""
    sql = f'''
        INSERT INTO "{graph_name}"."{label}" (start_id, end_id, properties)
        SELECT lf.ag_id, lt.ag_id,
               ag_catalog.agtype_build_map('via_table', %s::text)
          FROM {target_schema}."{edge_table}" e
          JOIN akg_uid_lookup lf ON lf.uid = e.from_uid::text
          JOIN akg_uid_lookup lt ON lt.uid = e.to_uid::text
        {limit_clause}
    '''
    cur = conn.execute(sql, (edge_table,))
    return cur.rowcount if cur.rowcount is not None else 0
