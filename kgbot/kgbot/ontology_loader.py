"""Read entity/edge descriptions from adaptive-kg's ontology.yaml.

kgbot consumes adaptive-kg's output via three artifacts:
  - profile.json     — schema + PII flags + value samples  (always read)
  - akg_<db>.*       — materialized SQL/AGE tables          (always queried)
  - ontology.yaml    — LLM-authored entity/edge descriptions (THIS MODULE)

Ontology descriptions are written by the configured Nemotron model during `akg propose` and
edited by the engineer during `akg review`. They contain domain semantics
(e.g. 'attendance is text-categorical, use COUNT(*) FILTER not SUM') that
profile.json doesn't carry. Threading them into kgbot's text-to-SQL
context prevents whole classes of model errors.

Optional read: missing file or parse error → empty meta lists, no exception.
Existing kgbot behavior preserved when ontology.yaml is absent (e.g. on
synthetic or pre-adaptive-kg datasets).
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from kgbot.endpoints.base import EdgeMeta, EntityMeta, GraphPath, PathHop


# Length cap per description — defense against LLM-written prompt injection
# even though the configured ingest model is trusted.
_DESC_MAX = 500
# Dossiers are multi-facet briefings (what-it-represents + key columns +
# typical questions + pitfalls) so they get a larger cap than a one-line desc.
_DOSSIER_MAX = 1800
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _sanitize(text: str | None, *, cap: int = _DESC_MAX) -> str:
    """Strip control chars + length-cap. Description text is rendered into
    the text-to-SQL system prompt, so we treat it like any other piece of
    LLM-written context: bound it, scrub control chars. `cap` overrides the
    default length bound (dossiers use a larger one)."""
    if not text:
        return ""
    cleaned = _CONTROL_RE.sub("", str(text)).strip()
    return cleaned[:cap]


def _snake(s: str) -> str:
    """PascalCase → snake_case. Matches how adaptive-kg's sql_generator
    derives table names from entity names (so 'BatchAssessmentSubject'
    becomes 'batch_assessment_subject' to align with entity_batch_assessment_subject).
    """
    out = []
    for i, ch in enumerate(s):
        if ch.isupper() and i > 0 and not s[i - 1].isupper():
            out.append("_")
        out.append(ch.lower())
    return re.sub(r"_+", "_", "".join(out)).strip("_")


def load(ontology_path: Path) -> tuple[list[EntityMeta], list[EdgeMeta]]:
    """Parse ontology.yaml → (entity_meta, edge_meta) lists.

    Returns ([], []) on any failure (missing file, bad YAML, missing
    expected keys). Callers should treat enrichment as opt-in / best-effort.
    """
    if not ontology_path.exists():
        return [], []
    try:
        doc = yaml.safe_load(ontology_path.read_text()) or {}
    except Exception:
        return [], []
    if not isinstance(doc, dict):
        return [], []

    entities: list[EntityMeta] = []
    for e in doc.get("entities", []) or []:
        try:
            name = e["name"]
            entities.append(EntityMeta(
                name=name,
                snake=_snake(name),
                source_table=e.get("source_table", ""),
                description=_sanitize(e.get("description")),
                card_template=_sanitize(e.get("card_template")),
                natural_keys=list(e.get("natural_keys") or []),
                dossier=_sanitize(e.get("dossier"), cap=_DOSSIER_MAX),
            ))
        except (KeyError, TypeError):
            continue

    edges: list[EdgeMeta] = []
    for ed in doc.get("edges", []) or []:
        try:
            edges.append(EdgeMeta(
                name=ed["name"],
                from_entity=ed["from_entity"],
                to_entity=ed["to_entity"],
                via_table=ed.get("via_table", ""),
                from_column=ed.get("from_column", ""),
                to_column=ed.get("to_column", ""),
                description=_sanitize(ed.get("description")),
            ))
        except (KeyError, TypeError):
            continue

    return entities, edges


def load_graph_paths(ontology_path: Path) -> list[GraphPath]:
    """Parse the top-level `graph_paths` list from ontology.yaml → GraphPath
    list. Separate from load() so the existing (entity, edge) contract stays
    a 2-tuple. Returns [] on any failure (best-effort, like load())."""
    if not ontology_path.exists():
        return []
    try:
        doc = yaml.safe_load(ontology_path.read_text()) or {}
    except Exception:
        return []
    if not isinstance(doc, dict):
        return []

    paths: list[GraphPath] = []
    for p in doc.get("graph_paths", []) or []:
        try:
            hops = []
            for h in p.get("hops", []) or []:
                hops.append(PathHop(
                    edge=h["edge"],
                    from_entity=h["from_entity"],
                    to_entity=h["to_entity"],
                    forward=bool(h.get("forward", True)),
                ))
            if not hops:
                continue   # a path with no hops is useless
            paths.append(GraphPath(
                from_entity=p["from_entity"],
                to_entity=p["to_entity"],
                hops=hops,
                purpose=_sanitize(p.get("purpose")),
            ))
        except (KeyError, TypeError):
            continue
    return paths
