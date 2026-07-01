"""Compare an adaptive-kg run against the hand-built magicbus-kg.

We treat magicbus-kg as ground truth produced by a competent human. The
adaptive pipeline isn't expected to match it exactly — it's expected to
*overlap meaningfully*. Specifically we measure:

  entity coverage   = |adaptive ∩ reference| / |reference|
  edge coverage     = |adaptive ∩ reference| / |reference|
  row-count match   = fraction of adaptive entities whose row count is within
                      1 order-of-magnitude of the matching reference entity

and we list the entities/edges adaptive *added* (worth a manual look) and
the ones it *missed* (the real failure mode to chase).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import psycopg

from adaptive_kg.config import Settings
from adaptive_kg.registry.db_registry import RegisteredDB


# Reference magicbus-kg lives in the `mart` schema of `magicbus_kg`.
REFERENCE_DB = "magicbus_kg"
REFERENCE_SCHEMA = "mart"
REFERENCE_ENTITY_PREFIX = "entity_"
REFERENCE_EDGE_PREFIX = "edge_"


@dataclass
class ReferenceReport:
    entities_reference: set[str] = field(default_factory=set)
    entities_adaptive:  set[str] = field(default_factory=set)
    edges_reference:    set[str] = field(default_factory=set)
    edges_adaptive:     set[str] = field(default_factory=set)
    entity_row_counts_ref:      dict[str, int] = field(default_factory=dict)
    entity_row_counts_adaptive: dict[str, int] = field(default_factory=dict)

    @property
    def entity_coverage(self) -> float:
        if not self.entities_reference:
            return 0.0
        return len(self.entities_reference & self.entities_adaptive) / len(self.entities_reference)

    @property
    def edge_coverage(self) -> float:
        if not self.edges_reference:
            return 0.0
        return len(self.edges_reference & self.edges_adaptive) / len(self.edges_reference)

    @property
    def edge_coverage_fuzzy(self) -> float:
        """Strip entity-name tokens from edge names before comparing.

        Reference uses `person_enrolled_in`, adaptive uses `enrolled_in` — these
        describe the same edge. The fuzzy metric reflects that. We use the union
        of entity names on BOTH sides as the strip vocabulary so we don't
        accidentally over-strip."""
        if not self.edges_reference:
            return 0.0
        vocab = {e.lower() for e in (self.entities_reference | self.entities_adaptive)}
        ref_n = {_strip_entity_tokens(e, vocab) for e in self.edges_reference}
        adp_n = {_strip_entity_tokens(e, vocab) for e in self.edges_adaptive}
        ref_n.discard("")
        adp_n.discard("")
        return len(ref_n & adp_n) / max(1, len(ref_n))

    @property
    def entity_jaccard(self) -> float:
        u = self.entities_reference | self.entities_adaptive
        return len(self.entities_reference & self.entities_adaptive) / len(u) if u else 0.0

    @property
    def missed_entities(self) -> list[str]:
        return sorted(self.entities_reference - self.entities_adaptive)

    @property
    def extra_entities(self) -> list[str]:
        return sorted(self.entities_adaptive - self.entities_reference)

    @property
    def missed_edges(self) -> list[str]:
        return sorted(self.edges_reference - self.edges_adaptive)

    @property
    def extra_edges(self) -> list[str]:
        return sorted(self.edges_adaptive - self.edges_reference)

    @property
    def row_count_ooom_match_rate(self) -> float:
        """Fraction of matched entities whose row counts agree within 1 OOM."""
        matched = self.entities_reference & self.entities_adaptive
        if not matched:
            return 0.0
        ok = 0
        for e in matched:
            ref = max(1, self.entity_row_counts_ref.get(e, 0))
            ad  = max(1, self.entity_row_counts_adaptive.get(e, 0))
            if abs(math.log10(ref) - math.log10(ad)) <= 1:
                ok += 1
        return ok / len(matched)

    def render(self) -> str:
        lines = []
        lines.append("=== reference comparison: adaptive vs magicbus-kg ===")
        lines.append(f"reference entities: {len(self.entities_reference)}")
        lines.append(f"adaptive  entities: {len(self.entities_adaptive)}")
        lines.append(f"entity coverage    : {self.entity_coverage:.2%}")
        lines.append(f"entity jaccard     : {self.entity_jaccard:.2%}")
        lines.append(f"reference edges    : {len(self.edges_reference)}")
        lines.append(f"adaptive  edges    : {len(self.edges_adaptive)}")
        lines.append(f"edge coverage      : {self.edge_coverage:.2%}   (strict name match)")
        lines.append(f"edge coverage fuzzy: {self.edge_coverage_fuzzy:.2%}   (after stripping entity-name tokens)")
        lines.append(f"row-count 1-OOM    : {self.row_count_ooom_match_rate:.2%}")
        if self.missed_entities:
            lines.append("")
            lines.append(f"missed entities (in reference, not in adaptive) [{len(self.missed_entities)}]:")
            for e in self.missed_entities:
                lines.append(f"  - {e}  (ref rows: {self.entity_row_counts_ref.get(e, 0):,})")
        if self.extra_entities:
            lines.append("")
            lines.append(f"extra entities (in adaptive, not in reference) [{len(self.extra_entities)}]:")
            for e in self.extra_entities:
                lines.append(f"  + {e}  (rows: {self.entity_row_counts_adaptive.get(e, 0):,})")
        if self.missed_edges:
            lines.append("")
            lines.append(f"missed edges [{len(self.missed_edges)}]:")
            for e in self.missed_edges:
                lines.append(f"  - {e}")
        if self.extra_edges:
            lines.append("")
            lines.append(f"extra edges [{len(self.extra_edges)}]:")
            for e in self.extra_edges:
                lines.append(f"  + {e}")
        return "\n".join(lines)


def _strip_entity_tokens(edge_name: str, entity_vocab: set[str]) -> str:
    """Remove entity-name tokens that appear at the head or tail of an edge name.

    Examples (entity_vocab = {person, batch, employer, ...}):
      person_enrolled_in       → enrolled_in
      placement_with_employer  → with        (placement + employer both stripped)
      batch_of_course          → of
      enrolled_in              → enrolled_in (unchanged)
    """
    parts = edge_name.split("_")
    while parts and parts[0] in entity_vocab:
        parts.pop(0)
    while parts and parts[-1] in entity_vocab:
        parts.pop()
    return "_".join(parts)


def _list_relations(cur, schema: str, prefix: str) -> dict[str, int]:
    cur.execute(
        """
        SELECT c.relname, c.reltuples::bigint
          FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
         WHERE n.nspname = %s AND c.relkind = 'r' AND c.relname LIKE %s
        """,
        (schema, prefix + "%"),
    )
    return {name[len(prefix):]: int(rows or 0) for name, rows in cur.fetchall()}


def _target_dsn(base_dsn: str, db: str) -> str:
    import urllib.parse
    p = urllib.parse.urlparse(base_dsn)
    return p._replace(path=f"/{db}").geturl()


def compare(db: RegisteredDB, settings: Settings) -> ReferenceReport:
    rpt = ReferenceReport()
    ref_dsn = _target_dsn(settings.akg_pg_dsn, REFERENCE_DB)
    adp_dsn = _target_dsn(settings.akg_pg_dsn, db.target_db)

    with psycopg.connect(ref_dsn, connect_timeout=10) as conn, conn.cursor() as cur:
        rpt.entity_row_counts_ref = _list_relations(cur, REFERENCE_SCHEMA, REFERENCE_ENTITY_PREFIX)
        rpt.entities_reference = {n.lower() for n in rpt.entity_row_counts_ref}
        edges = _list_relations(cur, REFERENCE_SCHEMA, REFERENCE_EDGE_PREFIX)
        rpt.edges_reference = {n.lower() for n in edges}

    with psycopg.connect(adp_dsn, connect_timeout=10) as conn, conn.cursor() as cur:
        rpt.entity_row_counts_adaptive = _list_relations(cur, db.target_schema, "entity_")
        rpt.entities_adaptive = {n.lower() for n in rpt.entity_row_counts_adaptive}
        a_edges = _list_relations(cur, db.target_schema, "edge_")
        rpt.edges_adaptive = {n.lower() for n in a_edges}

    return rpt
