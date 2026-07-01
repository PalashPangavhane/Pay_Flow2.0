"""Deterministically add FK + polymorphic edges the LLM propose pass missed.

The audit found the heuristic join detector caught ~9% of real FKs, so the
ontology was badly under-connected (no polymorphic edges at all — millions of
addressable/attachable/accountable relationships absent). Rather than re-run the
stochastic LLM propose (rename hazard, slow), we DETERMINISTICALLY derive edges
from the (now-fixed) join detector and graft them onto the existing ontology:

  * map each detected join's endpoints to existing entities (skip if either
    table isn't an entity);
  * build a well-formed Edge using the materializer's column convention
    (via_table holds the FK; from_column = via's PK; to_column = the FK);
  * polymorphic joins carry a type filter so a shared FK column resolves to the
    right target per discriminator value;
  * dedupe against edges the LLM already created.

Idempotent: re-running finds the grafted edges already present and adds nothing.
"""
from __future__ import annotations

from adaptive_kg.discover.join_graph import detect_heuristic_joins
from adaptive_kg.generate.sql_generator import _snake
from adaptive_kg.ontology.schema import Edge, Ontology


def _slug(from_entity: str, verb: str, to_entity: str) -> str:
    """The materialized edge table slug — must match sql_generator's naming so a
    UNIQUE edge name guarantees a unique table (no _2 suffix kgbot can't read)."""
    return f"{_snake(from_entity)}_{_snake(verb)}_{_snake(to_entity)}"


_AUTO_MARKER = "auto-derived from"


def augment_edges(ont: Ontology, profile: dict, dsn: str | None = None) -> list[Edge]:
    """Graft missing FK/polymorphic edges onto `ont` in place. Returns the list
    of edges added. Self-healing + idempotent: any edges from a PRIOR
    augmentation are removed first, then re-derived — so naming/logic changes
    take effect on re-run instead of being frozen by the old persisted edges.

    When `dsn` is given, the join detector VALUE-VALIDATES each name-matched FK
    against the rows (re-targets a false-friend name-match to the entity its
    values actually reference), so a heuristic edge is correct before it is
    grafted — not just plausible by name."""
    # drop prior auto-derived edges so we re-derive with current logic/naming
    ont.edges = [e for e in ont.edges if not (e.description or "").startswith(_AUTO_MARKER)]

    tables = profile.get("tables", [])
    joins = detect_heuristic_joins(tables, dsn=dsn)

    ent_by_table = {e.source_table: e for e in ont.entities}

    # Edge convention (entity-to-entity materialization):
    #   from_column = the FK column in the FROM entity (e.g. project_id, batch_id)
    #   to_column   = the referenced key in the TO entity (e.g. project_id, id)
    # The template joins entity_from.<from_column> = entity_to.<to_column>.
    # all materialized slugs in use — a new edge must get a UNIQUE name so its
    # table slug is unique (avoids the _2 suffix that kgbot can't reconstruct).
    taken_slugs = {_slug(e.from_entity, e.name, e.to_entity) for e in ont.edges}

    seen: set = set()
    added: list[Edge] = []
    for j in joins:
        from_ent = ent_by_table.get(j.from_table)   # table holding the FK
        to_ent = ent_by_table.get(j.to_table)       # referenced table
        if not from_ent or not to_ent or from_ent.name == to_ent.name:
            continue
        fk = j.from_column                            # FK column in the from entity
        ref = j.to_column                             # referenced key in the to entity
        type_val = j.type_value or ""
        ident = (from_ent.name, to_ent.name, fk, type_val)
        if ident in seen:
            continue
        seen.add(ident)

        # NORMALIZE: if an edge for this relationship already exists (typically
        # LLM-proposed with inconsistent columns), rewrite it to the convention
        # above so the entity-to-entity template materializes correctly. Match on
        # endpoints + the FK appearing as either of its columns.
        match = next((e for e in ont.edges
                      if e.from_entity == from_ent.name and e.to_entity == to_ent.name
                      and (e.type_filter_value or "") == type_val
                      and fk in (e.from_column, e.to_column)), None)
        if match is not None:
            match.from_column, match.to_column, match.via_table = fk, ref, j.from_table
            if j.via_type_column:
                match.type_filter_column = j.via_type_column
            continue

        # Choose a verb whose slug is unique. Default BELONGS_TO; if that slug is
        # already taken (a distinct relationship between the same entities — e.g.
        # attachment→person by profile_id vs attachable_id), qualify it by the FK
        # column so BOTH are individually addressable + descriptive.
        verb = "BELONGS_TO"
        if _slug(from_ent.name, verb, to_ent.name) in taken_slugs:
            qual = fk[:-3] if fk.lower().endswith("_id") else fk
            verb = f"BELONGS_TO_VIA_{qual.upper()}"
            base, i = verb, 2
            while _slug(from_ent.name, verb, to_ent.name) in taken_slugs:
                verb = f"{base}_{i}"
                i += 1
        taken_slugs.add(_slug(from_ent.name, verb, to_ent.name))

        desc = f"auto-derived from {j.from_table.split('.')[-1]}.{fk}"
        if j.kind == "polymorphic":
            desc += f" where {j.via_type_column}={type_val}"
        edge = Edge(
            name=verb,
            from_entity=from_ent.name, to_entity=to_ent.name,
            via_table=j.from_table, from_column=fk, to_column=ref,
            description=desc,
            type_filter_column=(j.via_type_column or ""),
            type_filter_value=type_val,
        )
        ont.edges.append(edge)
        added.append(edge)

    _dedupe_edge_slugs(ont)
    return added


def _dedupe_edge_slugs(ont: Ontology) -> None:
    """Ensure EVERY edge has a unique materialized slug — including LLM-vs-LLM
    collisions (the proposer sometimes emits two BELONGS_TO edges between the
    same entities via different FK columns). The first occurrence keeps its
    name; later duplicates are qualified by their FK column (BELONGS_TO_VIA_X),
    so each materializes to its own table and kgbot can reference all of them
    (no unreconstructable _2 suffix)."""
    seen: set[str] = set()
    for e in ont.edges:
        slug = _slug(e.from_entity, e.name, e.to_entity)
        if slug not in seen:
            seen.add(slug)
            continue
        qual = e.to_column[:-3] if e.to_column.lower().endswith("_id") else e.to_column
        verb = f"{e.name}_VIA_{qual.upper()}" if qual else e.name
        base, i = verb, 2
        while _slug(e.from_entity, verb, e.to_entity) in seen:
            verb = f"{base}_{i}"
            i += 1
        e.name = verb
        seen.add(_slug(e.from_entity, e.name, e.to_entity))
