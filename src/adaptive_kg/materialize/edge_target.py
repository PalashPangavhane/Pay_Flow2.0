"""Data-agnostic edge-target correction.

The propose pass guesses an edge's TARGET entity by NAME when the source declares no
foreign key (e.g. cm_centers.location_id → 'Location' because of the word 'location'),
which can be wrong — location_id is really an ADDRESS id, so the edge matches 61/453 and
every state collapses to one. That guess is frozen in ontology.yaml and a re-materialize
faithfully reuses it.

This validates each edge by the VALUE MATCH RATE of its referencing column against the
target's key. If the current target matches poorly AND another entity's key matches far
better, it RE-POINTS the edge to that entity. Corrects the ontology IN MEMORY only —
never writes ontology.yaml. Pure data (value overlap), no schema names. Returns a list
of corrections for logging.
"""
from __future__ import annotations

import urllib.parse

import psycopg


def _short(t: str) -> str:
    return t.split(".")[-1]


def _ref_and_key(edge, ent_by_name):
    """(ref_table, ref_col, key_table, key_col) — the FK side that points at the target,
    and the target's key it should match. Junction: the col lives on the via table;
    direct: on the from-entity."""
    to_ent = ent_by_name.get(edge.to_entity)
    if not to_ent:
        return None
    if edge.via_table:
        return (_short(edge.via_table), edge.to_column,
                _short(to_ent.source_table), to_ent.primary_key)
    from_ent = ent_by_name.get(edge.from_entity)
    if not from_ent:
        return None
    return (_short(from_ent.source_table), edge.from_column,
            _short(to_ent.source_table), edge.to_column)


def _match_rate(cur, ref_table, ref_col, key_table, key_col, sample=3000):
    """Fraction of (sampled, distinct, non-null) ref_col values that exist in key_col."""
    try:
        cur.execute(
            f'SELECT count(k."{key_col}"), count(*) FROM '
            f'(SELECT DISTINCT "{ref_col}" AS v FROM "{ref_table}" '
            f'  WHERE "{ref_col}" IS NOT NULL LIMIT {sample}) r '
            f'LEFT JOIN "{key_table}" k ON k."{key_col}"::text = r.v::text')
        matched, total = cur.fetchone()
        return (matched / total) if total else 0.0
    except Exception:
        return None


def correct_edge_targets(ont, dsn: str, *, low: float = 0.5, good: float = 0.9) -> list[dict]:
    ent_by_name = {e.name: e for e in ont.entities}
    corrections: list[dict] = []
    u = urllib.parse.urlparse(dsn)
    with psycopg.connect(dsn) as pg:
        pg.execute(f'SET search_path TO {u.path and "public"}')
        cur = pg.cursor()
        for edge in ont.edges:
            rk = _ref_and_key(edge, ent_by_name)
            if not rk:
                continue
            ref_t, ref_c, key_t, key_c = rk
            # ONLY a NAMED foreign key (location_id), never the generic 'id' — a bare
            # 'id' trivially matches its own table and overlaps other integer-id ranges,
            # producing spurious 100% self-matches. This is the key precision guard.
            if ref_c.lower() == "id" or not ref_c.lower().endswith("_id"):
                continue
            cur_rate = _match_rate(cur, ref_t, ref_c, key_t, key_c)
            if cur_rate is None or cur_rate >= low:
                continue                                  # missing or already a good match
            # find the entity whose key this column matches best — EXCLUDING the edge's
            # own from-entity (no self-loops) — and track the runner-up for a margin test.
            best_ent, best_rate, best_pk, second = None, cur_rate, None, cur_rate
            for cand in ont.entities:
                if cand.name in (edge.to_entity, edge.from_entity) or not cand.primary_key:
                    continue
                r = _match_rate(cur, ref_t, ref_c, _short(cand.source_table), cand.primary_key)
                if r is None:
                    continue
                if r > best_rate:
                    second, best_ent, best_rate, best_pk = best_rate, cand, r, cand.primary_key
                elif r > second:
                    second = r
            # re-point ONLY on a confident, UNIQUE winner: high absolute match AND a
            # clear margin over both the current target and the runner-up (else the
            # column's value-overlap is ambiguous — leave it for the auditor to flag).
            if best_ent and best_rate >= good and (best_rate - second) >= 0.3:
                corrections.append({
                    "edge": edge.name, "from": edge.from_entity,
                    "was": edge.to_entity, "was_rate": round(cur_rate, 3),
                    "now": best_ent.name, "now_rate": round(best_rate, 3),
                    "ref": f"{ref_t}.{ref_c}"})
                edge.to_entity = best_ent.name
                if not edge.via_table:
                    edge.to_column = best_pk
    return corrections


# NOTE: a "junction-swap" corrector was tried and REMOVED. It assumed an edge with
# from_column=<fk>, to_column=id was a broken junction (joining f.source_pk=link.from_column,
# t.source_pk=link.to_column). But the GENERATOR renders such an edge as a DIRECT edge
# (f.<fk> = t.id) — which is correct — because direct/junction is chosen by branch logic in
# sql_generator (no_real_fk / cols_exist), NOT by the column order. Scoring those edges with
# the junction template mislabels ~all of them as "swapped" (value match looked low) and
# "fixing" them just converts a working direct edge into an equivalent junction (net-zero at
# best, breakage at worst). Validate an edge against the SHAPE the generator will actually
# emit, never an assumed one. The genuinely-empty edges are orphaned FKs (values absent from
# the target table entirely) — a data gap the auditor flags, not a mapping the corrector fixes.
