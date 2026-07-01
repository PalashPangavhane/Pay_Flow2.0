"""Build a compact, deterministic schema description for the SQL agent.

Input: the ontology + the source-DB profile. Output: a plain-text block the
text-to-SQL LLM reads as its schema context.

The schema doc lists ONLY the materialized akg_<db>.entity_* / edge_* / card_*
tables — the raw source tables never appear. That means even if the LLM tries
to be clever and JOIN the raw `public.contacts`, the guard layer (or the DB
role) will block it.

PII columns get an explicit "DO NOT SELECT" block at the bottom — the LLM
honors it most of the time, the guard enforces it always.
"""

from __future__ import annotations

import re
from typing import Any

from adaptive_kg.ontology.schema import Edge, Entity, Ontology


_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def _snake(s: str) -> str:
    """PascalCase or UPPER_SNAKE -> lower_snake. Idempotent: never produces __ ."""
    out = []
    for i, ch in enumerate(s):
        # Insert underscore at a *case boundary*, but never adjacent to an
        # existing underscore (so UPPER_SNAKE stays single-underscored).
        if (ch.isupper() and i > 0
                and s[i - 1] != "_"
                and not s[i - 1].isupper()):
            out.append("_")
        out.append(ch.lower())
    return "".join(out).strip("_")


def _entity_columns(entity: Entity) -> list[str]:
    """Columns the SQL generator puts in entity_<name>.

    Mirrors generate.sql_generator._used_columns: PK + natural_keys +
    card-template placeholders, with PII columns excluded.
    """
    refs = _PLACEHOLDER_RE.findall(entity.card_template)
    keep_order = [entity.primary_key] + list(entity.natural_keys) + refs
    pii = set(entity.pii_columns)
    seen, out = set(), []
    for c in keep_order:
        if c in seen or c == "uid" or c in pii:
            continue
        seen.add(c)
        out.append(c)
    return out


def _column_type(profile: dict[str, Any], source_table: str, column: str) -> str:
    for t in profile.get("tables", []):
        if t["name"] != source_table:
            continue
        for c in t.get("columns", []):
            if c["name"] == column:
                return c.get("type", "text")
    return "text"


def build(
    *,
    ontology: Ontology,
    profile: dict[str, Any],
    target_schema: str,
) -> str:
    """Return a self-contained schema description ready to paste into an LLM prompt."""
    lines: list[str] = []

    lines.append("# Knowledge Graph schema (READ-ONLY).")
    lines.append(f"# All tables live in `{target_schema}`. Reference them as `{target_schema}.<table>`.")
    lines.append("# Common columns on every entity_* table: uid TEXT (PK), label TEXT, source_pk.")
    lines.append("")
    lines.append("## Entities")
    lines.append("")

    for ent in ontology.entities:
        snake = _snake(ent.name)
        cols = _entity_columns(ent)
        col_lines = ["uid TEXT NOT NULL  -- primary key",
                     "label TEXT NOT NULL",
                     "source_pk            -- original primary key from the source table"]
        for c in cols:
            t = _column_type(profile, ent.source_table, c)
            col_lines.append(f"{c} {t}")
        lines.append(f"### {target_schema}.entity_{snake}")
        if ent.description:
            lines.append(f"-- {ent.description}")
        lines.append(f"-- source: {ent.source_table}")
        lines.append("columns:")
        for cl in col_lines:
            lines.append(f"  - {cl}")
        lines.append("")

    if ontology.edges:
        lines.append("## Relationships (use these for JOINs)")
        lines.append("")
        for edge in ontology.edges:
            esnake = _snake(edge.name)
            fsnake = _snake(edge.from_entity)
            tsnake = _snake(edge.to_entity)
            lines.append(f"### {target_schema}.edge_{esnake}  ({edge.from_entity} -> {edge.to_entity})")
            if edge.description:
                lines.append(f"-- {edge.description}")
            lines.append("columns:")
            lines.append(f"  - from_uid TEXT  -- joins {target_schema}.entity_{fsnake}(uid)")
            lines.append(f"  - to_uid   TEXT  -- joins {target_schema}.entity_{tsnake}(uid)")
            lines.append(f"  - label    TEXT  -- always '{edge.name}'")
            lines.append("")

    pii_lines: list[str] = []
    for ent in ontology.entities:
        snake = _snake(ent.name)
        for c in ent.pii_columns:
            pii_lines.append(f"  - {target_schema}.entity_{snake}.{c}")
    if pii_lines:
        lines.append("## PII columns — NEVER SELECT, NEVER include in WHERE that exposes them")
        lines.extend(pii_lines)
        lines.append("")

    lines.append("## Rules")
    lines.append("- Read-only. Only SELECT/WITH queries.")
    lines.append("- Reference ONLY the tables above. No `public.*`, no other schemas.")
    lines.append("- For lookups, JOIN through the edge_* tables on from_uid/to_uid.")
    lines.append("- For aggregations, use GROUP BY explicitly.")
    lines.append("- Add LIMIT 1000 if your query could return many rows.")
    lines.append("- Cards (entity_*.text via card_*) are for narrative; aggregations use entity_*/edge_*.")

    return "\n".join(lines)


def banned_columns(ontology: Ontology, target_schema: str) -> list[str]:
    """Flat list of fully-qualified PII columns for the guard layer."""
    out = []
    for ent in ontology.entities:
        snake = _snake(ent.name)
        for c in ent.pii_columns:
            out.append(f"{target_schema}.entity_{snake}.{c}")
            out.append(c)  # bare-form too — guard catches `SELECT name` even unqualified
    # Dedupe while preserving order.
    seen, dedup = set(), []
    for x in out:
        if x not in seen:
            seen.add(x); dedup.append(x)
    return dedup
