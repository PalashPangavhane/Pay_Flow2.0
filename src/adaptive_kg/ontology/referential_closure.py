"""Referential closure — re-include tables that entity selection DROPPED but a
real foreign key references.

The LLM entity-design pass canonicalizes names ("Person not Candidate") and skips
tables it judges non-central, so a substantive table can be left out even though
another entity points at it (magicbus dropped `pm_candidates`, 710k rows, yet
`profiles.candidate_id` references it at 99%). The FK then has no target entity:
the edge can't be built and the table's rows are unqueryable — a silent hole that
no downstream corrector can fill because the target simply isn't there.

This closes the gap with the table-level analog of value-driven edge discovery:
let the actual references decide what belongs. A name-matched FK whose VALUES
resolve to a non-entity table's key means that table is real and missing, so we
synthesize a minimal entity for it and let normal edge discovery wire it up. Pure
data + the existing join detector; only value-confirmed, PK-bearing tables are
added (the table is materialized from source — nothing is fabricated).
"""
from __future__ import annotations

import re

import psycopg

from adaptive_kg.discover.join_graph import (
    _domain_prefixes, _match_rate, _singular)
from adaptive_kg.ontology.schema import Entity

_GOOD = 0.9


def _entity_name(short: str, prefixes: set[str], taken: set[str]) -> str:
    """`pm_candidates` -> `Candidate` (strip domain prefix, singularize, Pascal),
    uniquified against existing entity names."""
    name = short
    for p in prefixes:
        if name.startswith(p + "_"):
            name = name[len(p) + 1:]
            break
    name = _singular(name)
    pascal = "".join(w.capitalize() for w in name.split("_")) or "Entity"
    candidate, i = pascal, 2
    while candidate in taken:
        candidate = f"{pascal}{i}"
        i += 1
    return candidate


def _card(columns: list[dict]) -> str:
    """A minimal, valid card from real business columns (status/name/title), so the
    auto-included entity still renders a sensible card. Emits Jinja `{{ col }}`
    placeholders for columns that actually exist."""
    have = {c["name"] for c in columns}
    parts = [f"{c} {{{{ {c} }}}}" for c in ("name", "title", "status", "index_status")
             if c in have]
    body = "A record"
    if parts:
        body += " with " + ", ".join(parts)
    return body + "."


def close_referenced_tables(ont, profile: dict, dsn: str) -> list[dict]:
    """Add an entity for each non-entity table that a value-confirmed FK references.
    Mutates `ont.entities` in place; returns [{"name","table","rows","via"}]."""
    tables = profile.get("tables", [])
    by_name = {t["name"]: t for t in tables}
    ent_tables = {e.source_table for e in ont.entities}
    taken = {e.name for e in ont.entities}
    prefixes = _domain_prefixes(tables)

    # name-level FK candidates pointing at NON-entity tables (cheap: no DB)
    from adaptive_kg.discover.join_graph import detect_heuristic_joins
    cand: dict[str, list[tuple[str, str, str]]] = {}
    for j in detect_heuristic_joins(tables):            # dsn=None → name-only, fast
        if j.to_table not in ent_tables:
            cand.setdefault(j.to_table, []).append(
                (j.from_table, j.from_column, j.to_column))

    added: list[dict] = []
    if not cand:
        return added
    try:
        pg = psycopg.connect(dsn)
    except Exception:
        return added
    try:
        pg.execute("SET search_path TO public")
        cur = pg.cursor()
        for tbl, refs in cand.items():
            t = by_name.get(tbl)
            if not t:
                continue
            pks = [c["name"] for c in t["columns"] if c.get("is_pk")]
            if len(pks) != 1:
                continue                                # need a single usable PK
            # value-CONFIRM: at least one referencing FK actually resolves here
            via = None
            for ft, fc, tc in refs:
                r = _match_rate(cur, ft.split(".")[-1], fc, tbl.split(".")[-1], tc)
                if r is not None and r >= _GOOD:
                    via = (ft.split(".")[-1], fc, round(r, 3))
                    break
            if via is None:
                continue
            name = _entity_name(tbl.split(".")[-1], prefixes, taken)
            taken.add(name)
            ont.entities.append(Entity(
                name=name, source_table=tbl, primary_key=pks[0],
                natural_keys=[], pii_columns=[],
                description=(f"Auto-included by referential closure: referenced by a "
                             f"value-confirmed FK ({via[0]}.{via[1]} -> {via[2]:.0%}) but "
                             f"dropped during entity selection."),
                card_template=_card(t["columns"])))
            added.append({"name": name, "table": tbl, "rows": t.get("row_count"),
                          "via": f"{via[0]}.{via[1]} ({via[2]:.0%})"})
    finally:
        pg.close()
    return added
