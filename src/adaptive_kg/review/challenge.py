"""LLM-authored 'discussion' questions that probe domain-level decisions.

Where checkpoints.py emits mechanical questions ("this verb is generic"),
challenge.py detects STRUCTURAL PATTERNS in the ontology that signal a
non-obvious trade-off, then asks the configured Nemotron model to write a sharp engineer-facing
question about each. The engineer reads them to think — they're read-only
prompts (no structural mutation), surfaced alongside the actionable
edge_verb / entity_merge questions.

Detection is pure rules over (Ontology, profile.json) — no LLM. Question
authoring is LLM-driven so the wording stays domain-agnostic and adapts
to whatever schema we're reviewing.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from adaptive_kg.llm.client import LLMClient, LLMError
from adaptive_kg.ontology.schema import Ontology

from . import checkpoints


# Mirror checkpoints.GENERIC_VERBS — verbs the LLM defaulted to that warrant
# a domain-call from the engineer.
GENERIC_VERBS: set[str] = {"BELONGS_TO", "HAS", "RELATES_TO", "REFERENCES", "FOR"}


@dataclass
class Situation:
    """A detected pattern worth challenging the engineer on.

    `suppresses` lists the IDs of checkpoint questions this discussion
    subsumes (so the REPL drops the per-edge tactical question once the
    strategic discussion is on the page).
    """
    kind: str
    key: str                       # stable id slug
    title_hint: str                # one-line summary; LLM uses as a brief
    facts: dict[str, Any]          # structured payload the LLM authors from
    suppresses: list[str] = field(default_factory=list)


# ─── detectors ──────────────────────────────────────────────────────────────

def detect_edge_clusters(ont: Ontology) -> list[Situation]:
    """≥2 generic-verb edges from the SAME from_entity via the SAME via_table.

    Signals that via_table is acting as a multi-FK fact table, not a row-per-
    relationship table. Forces the engineer to decide: distinct relationships,
    or one super-relationship?
    """
    grouped: dict[tuple[str, str], list] = defaultdict(list)
    for e in ont.edges:
        if e.name in GENERIC_VERBS:
            grouped[(e.from_entity, e.via_table)].append(e)
    out: list[Situation] = []
    for (frm, via), edges in grouped.items():
        if len(edges) < 2:
            continue
        suppresses = [
            f"verb:{e.from_entity}:{e.name}:{e.to_entity}:{e.via_table}" for e in edges
        ]
        out.append(Situation(
            kind="edge_cluster",
            key=f"{frm}__via__{via}",
            title_hint=(f"{frm} has {len(edges)} generic-verb edges via {via} "
                        f"(to {', '.join(e.to_entity for e in edges)})"),
            facts={
                "from_entity": frm,
                "via_table": via,
                "edges": [
                    {"verb": e.name, "to_entity": e.to_entity,
                     "from_column": e.from_column, "to_column": e.to_column,
                     "description": e.description}
                    for e in edges
                ],
            },
            suppresses=suppresses,
        ))
    return out


def detect_ambiguous_targets(ont: Ontology) -> list[Situation]:
    """N≥3 distinct from_entities all point at the same to_entity.

    Forces the engineer to decide: is that target a single shared instance
    across all callers, or do the relationships mean different things?
    """
    by_to: dict[str, list] = defaultdict(list)
    for e in ont.edges:
        by_to[e.to_entity].append(e)
    out: list[Situation] = []
    for tgt, edges in by_to.items():
        from_entities = sorted({e.from_entity for e in edges})
        if len(from_entities) < 3:
            continue
        out.append(Situation(
            kind="ambiguous_target",
            key=f"target__{tgt}",
            title_hint=(f"{len(from_entities)} entities all reference {tgt} "
                        f"({', '.join(from_entities)})"),
            facts={
                "target": tgt,
                "from_entities": from_entities,
                "edges": [
                    {"from_entity": e.from_entity, "verb": e.name,
                     "via_table": e.via_table, "to_column": e.to_column}
                    for e in edges
                ],
            },
        ))
    return out


def detect_subtype_smells(ont: Ontology, profile: dict[str, Any]) -> list[Situation]:
    """Entity A's source_table holds an FK to Entity B's source_table AND the
    row counts are within ±20%. Suggests A IS_A B rather than A HAS_A B.
    """
    table_lookup = {t["name"]: t for t in profile.get("tables", [])}
    ent_by_table = {e.source_table: e for e in ont.entities}
    out: list[Situation] = []
    for a in ont.entities:
        a_table = table_lookup.get(a.source_table)
        if not a_table:
            continue
        a_rows = a_table.get("row_count") or 0
        for col in a_table.get("columns", []):
            fk = col.get("fk")
            if not fk:
                continue
            target_table = f"{fk.get('schema', 'public')}.{fk['table']}"
            b = ent_by_table.get(target_table)
            if not b or b.name == a.name:
                continue
            b_table = table_lookup.get(target_table)
            if not b_table:
                continue
            b_rows = b_table.get("row_count") or 0
            if a_rows == 0 or b_rows == 0:
                continue
            ratio = min(a_rows, b_rows) / max(a_rows, b_rows)
            if ratio < 0.80:
                continue
            out.append(Situation(
                kind="subtype",
                key=f"subtype__{a.name}__{b.name}",
                title_hint=(f"{a.name} has a 1:~1 FK to {b.name} "
                            f"({a_rows:,} vs {b_rows:,} rows)"),
                facts={
                    "sub_entity": a.name, "sub_table": a.source_table, "sub_rows": a_rows,
                    "super_entity": b.name, "super_table": b.source_table, "super_rows": b_rows,
                    "fk_column": col["name"],
                },
            ))
            break  # one subtype smell per entity is enough; avoid double-flagging
    return out


def detect_lookup_or_entity(ont: Ontology, profile: dict[str, Any]) -> list[Situation]:
    """Tiny entity (<2% of largest entity's rows) referenced by ≥5 edges.

    Suggests it might be lookup/master data, not a first-class entity. The
    engineer decides: keep as entity with cards + edges, or demote to a
    column-attribute on the things that reference it?
    """
    table_lookup = {t["name"]: t for t in profile.get("tables", [])}
    # Largest entity row count, used as the relative threshold.
    largest = max((table_lookup.get(e.source_table, {}).get("row_count") or 0
                   for e in ont.entities), default=0)
    if largest == 0:
        return []

    # Count edges pointing AT each entity.
    incoming: dict[str, int] = defaultdict(int)
    for e in ont.edges:
        incoming[e.to_entity] += 1

    out: list[Situation] = []
    for ent in ont.entities:
        rows = (table_lookup.get(ent.source_table, {}).get("row_count") or 0)
        if rows == 0:
            continue
        rel_size = rows / largest
        if rel_size > 0.02:    # not tiny enough
            continue
        if incoming[ent.name] < 5:
            continue
        out.append(Situation(
            kind="lookup_or_entity",
            key=f"lookup__{ent.name}",
            title_hint=(f"{ent.name} is tiny ({rows:,} rows, {rel_size:.1%} of "
                        f"largest entity) but referenced by {incoming[ent.name]} edges"),
            facts={
                "entity": ent.name, "source_table": ent.source_table, "rows": rows,
                "incoming_edge_count": incoming[ent.name],
                "relative_size_pct": round(rel_size * 100, 2),
            },
        ))
    return out


def detect_pii_strategy(ont: Ontology) -> list[Situation]:
    """Entity declaring ≥3 PII columns AND whose card_template references at
    least one of them. The engineer picks a masking strategy."""
    out: list[Situation] = []
    for ent in ont.entities:
        if len(ent.pii_columns) < 3:
            continue
        pii_in_card = [c for c in ent.pii_columns if "{{ " + c + " }}" in ent.card_template
                       or "{{" + c + "}}" in ent.card_template]
        if not pii_in_card:
            continue
        out.append(Situation(
            kind="pii_strategy",
            key=f"pii__{ent.name}",
            title_hint=(f"{ent.name} card uses {len(pii_in_card)} PII columns "
                        f"({', '.join(pii_in_card)})"),
            facts={
                "entity": ent.name,
                "pii_columns": list(ent.pii_columns),
                "pii_in_card": pii_in_card,
                "card_template_excerpt": ent.card_template[:200],
            },
        ))
    return out


def detect_all(ont: Ontology, profile: dict[str, Any]) -> list[Situation]:
    return (
        detect_edge_clusters(ont)
        + detect_ambiguous_targets(ont)
        + detect_subtype_smells(ont, profile)
        + detect_lookup_or_entity(ont, profile)
        + detect_pii_strategy(ont)
    )


# ─── LLM authoring ──────────────────────────────────────────────────────────

_SYSTEM = (
    "You are pair-reviewing an AI-generated knowledge-graph schema with a "
    "senior data engineer. Write ONE sharp question about a specific schema "
    "decision with a non-obvious trade-off.\n\n"
    "RULES:\n"
    "- 3 to 5 sentences. Plain English prose. No bullet lists in the body.\n"
    "- Reference the specific entities and tables from the situation data.\n"
    "- State the trade-off explicitly. Don't hedge.\n"
    "- The engineer is your peer — no patronizing prefaces.\n"
    "- The question is schema-agnostic; reason from the structural facts given, "
    "do not invent domain assumptions about what the entities 'really mean'.\n"
    "- End with a phrase that invites a decision.\n\n"
    "OUTPUT FORMAT — emit EXACTLY these two parts:\n"
    "1) The question body (3-5 sentences).\n"
    "2) A final line of the literal form:\n"
    "       Options: <action1> | <action2> | <action3>\n"
    "Each option is a single short snake_case keyword."
)


def _build_user_prompt(s: Situation) -> str:
    return (
        f"Situation kind: {s.kind}\n"
        f"One-line summary: {s.title_hint}\n\n"
        f"Structured facts:\n```yaml\n{_fmt_facts(s.facts)}\n```\n\n"
        f"Author the question now."
    )


def _fmt_facts(facts: dict[str, Any]) -> str:
    import yaml
    return yaml.safe_dump(facts, sort_keys=False, default_flow_style=False, width=120).strip()


def author(situations: list[Situation], llm: LLMClient | None,
           *, on_progress=None, on_skip=None) -> list[checkpoints.Question]:
    """For each Situation, call the LLM to write a discussion question.
    Returns the Question list (already in checkpoints.Question shape so the
    REPL can treat them uniformly)."""
    if llm is None or not situations:
        return []
    qs: list[checkpoints.Question] = []
    for i, s in enumerate(situations, start=1):
        if on_progress:
            on_progress(i, len(situations))
        try:
            resp = llm.chat(system=_SYSTEM, user=_build_user_prompt(s),
                            max_tokens=4000, temperature=0.4)
        except LLMError as e:
            if on_skip:
                on_skip(s, f"{type(e).__name__}: {e}")
            continue
        body, options = _parse_authored(resp.content)
        if not body or not options:
            if on_skip:
                on_skip(s, "could not parse Options: line")
            continue
        qs.append(checkpoints.Question(
            id=f"discussion:{s.kind}:{s.key}",
            kind="discussion",
            title=s.title_hint,
            context=[body],
            payload={
                "options": options,
                "suppresses": s.suppresses,
                "situation_kind": s.kind,
            },
        ))
    return qs


def _parse_authored(text: str) -> tuple[str, list[str]]:
    """Split LLM output into (body, options). Returns ('', []) on parse failure."""
    lines = text.strip().splitlines()
    options: list[str] = []
    body_end = len(lines)
    for i in range(len(lines) - 1, -1, -1):
        s = lines[i].strip()
        if s.lower().startswith("options:"):
            opts_text = s.split(":", 1)[1].strip()
            options = [o.strip() for o in opts_text.split("|") if o.strip()]
            body_end = i
            break
    body = "\n".join(lines[:body_end]).strip()
    return (body, options)
