"""Re-mask step — rebuild per-tier masked cards + labels from the official's
signed PII policy.

Decoupled from materialize (which is PII-blind). Re-runnable whenever the official
changes the policy, with NO re-materialize. For each entity, per tier T in {0,1,2}:

  entity_<e>.label / label_t1 / label_t2  — the label, masked to the entity type
                                            tag when its source column's min_tier > T
  card_<e>.text  / text_t1  / text_t2     — card text with min_tier>T columns → '•••'

The gateway serves the column matching the caller's tier (label_t{tier}/text_t{tier},
falling back to the base label/text = tier 0 / public). Columns not in the policy
are public (min_tier 0). "hidden" → visible to no tier.
"""
from __future__ import annotations

from adaptive_kg.generate.sql_generator import (
    _all_null_columns, _card_select_expr, _label_column, _snake, _ident,
    _used_columns,
)
from adaptive_kg.ontology.schema import Ontology

TIERS = (0, 1, 2)


def min_tier_of(policy: dict, col: str) -> int:
    """Lowest tier that may see `col`. Not in policy → public (0)."""
    rec = policy.get(col)
    if rec is None:
        return 0
    mt = rec.get("min_tier", 2)
    return 3 if str(mt).lower() == "hidden" else int(mt)


def _label_expr(entity, label_col: str | None, restricted: set) -> str:
    if not label_col or label_col in restricted:
        return f"'{entity.name}'::text"
    return f"COALESCE(NULLIF(e.{_ident(label_col)}::text, ''), '{entity.name}')"


def generate_remask(ont: Ontology, target_schema: str, policy: dict,
                    profile: dict | None = None) -> str:
    """SQL that (re)builds per-tier masked label_t* + text_t* columns."""
    src_by_table: dict = {}
    for t in (profile or {}).get("tables", []):
        src_by_table[t["name"]] = t.get("columns", [])

    parts = ["-- re-mask: per-tier masked cards + labels from the PII policy", "BEGIN;"]
    for entity in ont.entities:
        e = _snake(entity.name)
        src_cols = src_by_table.get(entity.source_table)
        cols = _used_columns(entity, src_cols)
        absent = _all_null_columns(src_cols)       # card refs not materialized
        label_col = _label_column(cols, entity, src_cols)
        # per tier: the columns whose min_tier EXCEEDS that tier → must be masked
        restr = {T: {c for c in cols if min_tier_of(policy, c) > T} for T in TIERS}

        parts += [
            f'ALTER TABLE {target_schema}.entity_{e} ADD COLUMN IF NOT EXISTS label_t1 text;',
            f'ALTER TABLE {target_schema}.entity_{e} ADD COLUMN IF NOT EXISTS label_t2 text;',
            f'UPDATE {target_schema}.entity_{e} AS e SET '
            f'label = {_label_expr(entity, label_col, restr[0])}, '
            f'label_t1 = {_label_expr(entity, label_col, restr[1])}, '
            f'label_t2 = {_label_expr(entity, label_col, restr[2])};',
            f'ALTER TABLE {target_schema}.card_{e} ADD COLUMN IF NOT EXISTS text_t1 text;',
            f'ALTER TABLE {target_schema}.card_{e} ADD COLUMN IF NOT EXISTS text_t2 text;',
            f'ALTER TABLE {target_schema}.card_{e} ADD COLUMN IF NOT EXISTS label_t1 text;',
            f'ALTER TABLE {target_schema}.card_{e} ADD COLUMN IF NOT EXISTS label_t2 text;',
            f'UPDATE {target_schema}.card_{e} AS c SET '
            f'text = {_card_select_expr(entity, restr[0], absent)}, '
            f'text_t1 = {_card_select_expr(entity, restr[1], absent)}, '
            f'text_t2 = {_card_select_expr(entity, restr[2], absent)}, '
            f'label = e.label, label_t1 = e.label_t1, label_t2 = e.label_t2 '
            f'FROM {target_schema}.entity_{e} AS e WHERE c.uid = e.uid;',
        ]
    parts.append("COMMIT;")
    return "\n".join(parts)
