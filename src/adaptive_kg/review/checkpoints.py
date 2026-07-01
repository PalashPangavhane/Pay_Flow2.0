"""Generate review questions from pass outputs + ontology.

Each function takes inputs it needs (already loaded) and returns a list of
Question. Pure functions — no I/O — so they're trivially testable.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from adaptive_kg.ontology.schema import Ontology


# Edges with these names get flagged for review — too generic to be useful for
# card-text natural language or distinguishing relationships.
GENERIC_VERBS: set[str] = {"BELONGS_TO", "HAS", "RELATES_TO", "REFERENCES", "FOR"}

# A join column whose null_frac exceeds this gets flagged — likely a sparse FK.
NULL_FRAC_THRESHOLD: float = 0.30


@dataclass
class Question:
    """A single review prompt.

    - `id` is stable across reruns so the REPL can skip already-answered ones.
    - `kind` selects the REPL's prompt template + override-write logic.
    - `payload` carries the raw fields the override-writer needs (entity name,
      edge tuple, etc.). The REPL never invents these; it just shows them.
    """
    id: str
    kind: str
    title: str
    context: list[str] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)


def entity_merge_questions(rename_map: dict[str, Any]) -> list[Question]:
    """Pass 4 emitted entity_renames. When ≥2 old names → same new name, that's
    a merge — destructive, worth confirming."""
    merges: dict[str, list[str]] = defaultdict(list)
    for old, new in (rename_map or {}).get("entity_renames", {}).items():
        merges[new].append(old)

    out: list[Question] = []
    for new, olds in merges.items():
        if len(olds) < 2:
            continue
        olds_sorted = sorted(olds)
        out.append(Question(
            id=f"merge:{new}:{','.join(olds_sorted)}",
            kind="entity_merge",
            title=f"Merge {' + '.join(olds_sorted)} → {new}",
            context=[
                f"AI's pass-4 rename map collapses {len(olds_sorted)} entities into a single one.",
                f"Sources being merged: {', '.join(olds_sorted)}",
                f"Target name: {new}",
                "If you approve, every reference to the old names becomes the target.",
            ],
            payload={"merged_into": new, "sources": olds_sorted},
        ))
    return out


def generic_verb_questions(ontology: Ontology,
                           suppress_ids: set[str] | None = None) -> list[Question]:
    """Edges using a generic verb. Schema-agnostic — flags any edge whose
    verb is in GENERIC_VERBS regardless of the entity domain.

    `suppress_ids`: question IDs that have already been subsumed by a higher-
    level discussion question (e.g. a per-from_entity edge cluster). Those
    are dropped from this checkpoint so the engineer isn't asked twice."""
    suppress_ids = suppress_ids or set()
    out: list[Question] = []
    for e in ontology.edges:
        if e.name not in GENERIC_VERBS:
            continue
        qid = f"verb:{e.from_entity}:{e.name}:{e.to_entity}:{e.via_table}"
        if qid in suppress_ids:
            continue
        out.append(Question(
            id=qid,
            kind="edge_verb",
            title=f"Generic verb on edge: {e.from_entity} --{e.name}--> {e.to_entity}",
            context=[
                f"via {e.via_table}",
                f"join: {e.from_column} → {e.to_column}",
                f"description: {e.description or '(none)'}",
                f"'{e.name}' is generic. A specific verb describing the actual "
                f"relationship (one tied to the entity pair and via table) "
                f"makes card text and SQL queries clearer.",
            ],
            payload={
                "from_entity": e.from_entity, "to_entity": e.to_entity,
                "old_name": e.name, "via_table": e.via_table,
            },
        ))
    return out


def _null_frac_index(profile: dict[str, Any]) -> dict[tuple[str, str], float]:
    """Build {(table_name, column_name): null_frac} lookup from profile.json."""
    out: dict[tuple[str, str], float] = {}
    for t in profile.get("tables", []):
        for c in t.get("columns", []):
            nf = c.get("null_frac")
            if nf is not None:
                out[(t["name"], c["name"])] = float(nf)
    return out


def weak_join_questions(ontology: Ontology, profile: dict[str, Any]) -> list[Question]:
    """Edges whose chosen join column has null_frac above threshold —
    likely sparse, could produce orphaned edges at materialize."""
    nf = _null_frac_index(profile)
    out: list[Question] = []
    for e in ontology.edges:
        f = nf.get((e.via_table, e.from_column))
        t = nf.get((e.via_table, e.to_column))
        worst = max((f or 0.0), (t or 0.0))
        if worst < NULL_FRAC_THRESHOLD:
            continue
        out.append(Question(
            id=f"weakjoin:{e.from_entity}:{e.name}:{e.to_entity}:{e.via_table}",
            kind="weak_join",
            title=f"Weak join column on edge: {e.from_entity} --{e.name}--> {e.to_entity}",
            context=[
                f"via {e.via_table}",
                f"from_column: {e.from_column}  null_frac={f if f is not None else '?'}",
                f"to_column:   {e.to_column}    null_frac={t if t is not None else '?'}",
                f"At least one column is {worst:.0%} NULL — many rows won't join.",
                "Approve if expected sparse, otherwise reject the edge.",
            ],
            payload={
                "from_entity": e.from_entity, "to_entity": e.to_entity,
                "old_name": e.name, "via_table": e.via_table,
            },
        ))
    return out


def coverage_addition_questions(coverage: dict[str, Any]) -> list[Question]:
    """Pass 5 coverage_critique flagged tables to add as new entities."""
    out: list[Question] = []
    for m in (coverage or {}).get("missed", []):
        if m.get("verdict") != "entity":
            continue
        out.append(Question(
            id=f"coverage:{m['table']}",
            kind="coverage_add",
            title=f"AI proposed adding entity for: {m['table']}",
            context=[
                f"suggested name: {m.get('suggested_name', '?')}",
                f"reason: {m.get('reason', '(none)')}",
                "Approve = keep the new entity. Reject = drop it.",
            ],
            payload={
                "source_table": m["table"],
                "suggested_name": m.get("suggested_name"),
            },
        ))
    return out


def gold_partial_questions(gold: dict[str, Any]) -> list[Question]:
    """Pass 6 gold_coverage flagged questions the ontology can't fully answer."""
    out: list[Question] = []
    for q in (gold or {}).get("per_question", []):
        verdict = q.get("verdict")
        if verdict not in ("partial", "out_of_scope"):
            continue
        out.append(Question(
            id=f"gold:{q.get('id', '?')}",
            kind="gold_partial",
            title=f"Gold question marked '{verdict}': {q.get('id', '?')}",
            context=[
                f"missing entities: {', '.join(q.get('missing', [])) or '(none)'}",
                f"needs columns: {', '.join(q.get('needs_columns', [])) or '(none)'}",
                "No structural override here — just an FYI for the engineer.",
                "Acknowledge to record you've seen it.",
            ],
            payload={"question_id": q.get("id"), "verdict": verdict},
        ))
    return out


def bypass_drop_questions(bypass_report: dict[str, Any] | None) -> list[Question]:
    """L1 bypasses that DROPPED an entity — confirm with engineer."""
    if not bypass_report:
        return []
    out: list[Question] = []
    for entry in bypass_report.get("dropped_entities", []):
        out.append(Question(
            id=f"bypass:{entry.get('entity', '?')}",
            kind="bypass_drop",
            title=f"L1 bypass dropped entity: {entry.get('entity', '?')}",
            context=[
                f"rule: {entry.get('rule', '?')}",
                f"reason: {entry.get('reason', '(none)')}",
                "Engineer can confirm or override (restore the entity).",
            ],
            payload={"entity": entry.get("entity")},
        ))
    return out


def collect_all(
    *,
    ontology: Ontology,
    profile: dict[str, Any],
    rename_map: dict[str, Any] | None = None,
    coverage: dict[str, Any] | None = None,
    gold: dict[str, Any] | None = None,
    bypass_report: dict[str, Any] | None = None,
    suppress_ids: set[str] | None = None,
) -> list[Question]:
    """All six checkpoint generators, in display order.

    `suppress_ids`: question IDs already subsumed by a higher-level
    discussion question (from challenge.py). The matching tactical questions
    are dropped so the engineer isn't asked twice for the same edge.
    """
    suppress_ids = suppress_ids or set()
    return (
        entity_merge_questions(rename_map or {})
        + bypass_drop_questions(bypass_report)
        + coverage_addition_questions(coverage or {})
        + generic_verb_questions(ontology, suppress_ids=suppress_ids)
        + weak_join_questions(ontology, profile)
        + gold_partial_questions(gold or {})
    )
