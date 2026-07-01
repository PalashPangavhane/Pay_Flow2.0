"""Apply review_overrides.yaml to ontology.yaml.

Idempotent by design: always start from ontology.original.yaml (the post-propose
draft, never overwritten) and re-apply the full overrides file. This way the
engineer can change their mind, edit overrides.yaml by hand, and re-apply
without ratcheting.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml

from adaptive_kg.ontology.schema import Edge, Entity, Ontology, load as load_ont, save as save_ont


def overrides_path(ontology_dir: Path) -> Path:
    return ontology_dir / "review_overrides.yaml"


def original_path(ontology_dir: Path) -> Path:
    return ontology_dir / "ontology.original.yaml"


def applied_path(ontology_dir: Path) -> Path:
    return ontology_dir / "ontology.yaml"


def snapshot_original_if_missing(ontology_dir: Path) -> None:
    """First review call: stash the AI's draft so overrides are always
    re-applied from a stable baseline."""
    orig = original_path(ontology_dir)
    if not orig.exists():
        shutil.copy(applied_path(ontology_dir), orig)


def load_overrides(ontology_dir: Path) -> dict[str, Any]:
    p = overrides_path(ontology_dir)
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text()) or {}


def save_overrides(ontology_dir: Path, overrides: dict[str, Any]) -> None:
    p = overrides_path(ontology_dir)
    p.write_text(yaml.safe_dump(overrides, sort_keys=False))


def apply_to_ontology(ont: Ontology, overrides: dict[str, Any]) -> Ontology:
    """Pure function: returns a new Ontology with overrides applied.

    Order matters — drops first (so we don't waste work renaming things we're
    about to delete), then renames, then additions.
    """
    if not overrides:
        return ont

    # ── drops ────────────────────────────────────────────────────────────────
    drop_entity_names = set(overrides.get("entity_drops", []) or [])
    entities = [e for e in ont.entities if e.name not in drop_entity_names]

    dropped_edges = overrides.get("edge_drops", []) or []
    drop_edge_keys = {
        (d["from_entity"], d["to_entity"], d["old_name"]) for d in dropped_edges
    }
    edges = [
        e for e in ont.edges
        if (e.from_entity, e.to_entity, e.name) not in drop_edge_keys
    ]
    # Also drop edges whose endpoints were dropped.
    edges = [
        e for e in edges
        if e.from_entity not in drop_entity_names
        and e.to_entity not in drop_entity_names
    ]

    # ── entity renames (cascades to edge endpoints) ──────────────────────────
    ent_renames = overrides.get("entity_renames", {}) or {}
    if ent_renames:
        new_entities: list[Entity] = []
        seen_names: set[str] = set()
        for e in entities:
            new_name = ent_renames.get(e.name, e.name)
            if new_name in seen_names:
                # Merge: skip the duplicate; the first instance keeps the slot.
                continue
            seen_names.add(new_name)
            new_entities.append(e.model_copy(update={"name": new_name}))
        entities = new_entities
        edges = [
            e.model_copy(update={
                "from_entity": ent_renames.get(e.from_entity, e.from_entity),
                "to_entity":   ent_renames.get(e.to_entity, e.to_entity),
            })
            for e in edges
        ]

    # ── edge renames (verb swap) ─────────────────────────────────────────────
    edge_renames = overrides.get("edge_renames", []) or []
    rename_index = {
        (r["from_entity"], r["to_entity"], r["old_name"]): r["new_name"]
        for r in edge_renames
    }
    new_edges: list[Edge] = []
    for e in edges:
        new_name = rename_index.get((e.from_entity, e.to_entity, e.name))
        if new_name:
            new_edges.append(e.model_copy(update={"name": new_name}))
        else:
            new_edges.append(e)
    edges = new_edges

    # ── PII overrides ────────────────────────────────────────────────────────
    pii_over = overrides.get("entity_pii_overrides", {}) or {}
    if pii_over:
        entities = [
            e.model_copy(update={
                "pii_columns": list(pii_over[e.name]["pii_columns"]),
            }) if e.name in pii_over and "pii_columns" in pii_over[e.name] else e
            for e in entities
        ]

    return ont.model_copy(update={"entities": entities, "edges": edges})


class OverrideValidationError(RuntimeError):
    """Raised when overrides produce an ontology that Pydantic rejects.
    The applied ontology.yaml is restored from the original before raising."""


def write_applied(ontology_dir: Path, overrides: dict[str, Any]) -> Ontology:
    """End-to-end: load original → apply overrides → save → reload-validate.

    Safety net: `model_copy(update=...)` skips Pydantic validators, so the
    engineer can technically slip a bad name (e.g. "person_v2" instead of
    "Person") through apply_to_ontology. After saving, we reload ontology.yaml
    via load_ont() which DOES run validators. If that fails, we restore the
    original and surface the error — so materialize never sees broken input.
    """
    snapshot_original_if_missing(ontology_dir)
    base = load_ont(original_path(ontology_dir))
    applied = apply_to_ontology(base, overrides)
    save_ont(applied, applied_path(ontology_dir))

    try:
        load_ont(applied_path(ontology_dir))  # round-trip via validators
    except Exception as e:
        shutil.copy(original_path(ontology_dir), applied_path(ontology_dir))
        raise OverrideValidationError(
            f"Overrides produced an invalid ontology — restored original. "
            f"Edit review_overrides.yaml to fix, then re-run `akg review`. "
            f"Pydantic error: {e}"
        ) from e
    return applied
