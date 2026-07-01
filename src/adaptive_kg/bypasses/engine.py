"""Orchestrator. Walks the enabled rules from bypasses.yaml, runs each
rule's detect+apply against every entity, returns the mutated ontology +
a report.

Edges referencing dropped entities are pruned to keep the ontology valid.

The engine is INTENTIONALLY stateless across runs — each `apply_all` reads
the bypass YAML fresh. That way customers can edit `conf/bypasses.yaml`
without restarting anything.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg

from adaptive_kg.bypasses import config as bp_config
from adaptive_kg.bypasses import rules as bp_rules
from adaptive_kg.ontology.schema import Ontology


@dataclass
class BypassAction:
    rule: str
    target: str          # entity or edge name
    description: str     # human-readable


@dataclass
class BypassReport:
    actions: list[BypassAction] = field(default_factory=list)
    dropped_entities: list[str] = field(default_factory=list)
    dropped_edges: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def render(self) -> str:
        if not (self.actions or self.dropped_entities or self.dropped_edges or self.errors):
            return "(no bypasses fired)"
        lines = []
        for a in self.actions:
            lines.append(f"  [{a.rule}] {a.description}")
        if self.dropped_entities:
            lines.append(f"  dropped entities: {', '.join(self.dropped_entities)}")
        if self.dropped_edges:
            lines.append(f"  dropped edges:    {', '.join(self.dropped_edges)}")
        for e in self.errors:
            lines.append(f"  ERROR: {e}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": [a.__dict__ for a in self.actions],
            "dropped_entities": self.dropped_entities,
            "dropped_edges":    self.dropped_edges,
            "errors":           self.errors,
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))


def apply_all(
    ontology: Ontology,
    profile: dict[str, Any],
    source_dsn: str,
    *,
    bypass_config_path: Path | None = None,
) -> tuple[Ontology, BypassReport]:
    """Run every enabled bypass rule against `ontology`. Returns the same
    ontology object (mutated in place) + a structured report.

    `source_dsn` is the Postgres DSN of the LOCAL MIRROR (post-snapshot),
    because all detectors need to introspect the actual data."""
    cfg = bp_config.load(bypass_config_path)
    rules = bp_config.enabled_rules(cfg)
    report = BypassReport()

    if not rules:
        return ontology, report

    # Tag every entity with the mission so name-pattern rules can read it
    # without changing the detector signature.
    for ent in ontology.entities:
        ent._mission = ontology.mission  # type: ignore[attr-defined]
        ent._drop = False                # type: ignore[attr-defined]

    with psycopg.connect(source_dsn, connect_timeout=15, autocommit=True) as conn:
        for rule_name, rule_params in rules:
            detect = getattr(bp_rules, f"detect_{rule_name}", None)
            apply  = getattr(bp_rules, f"apply_{rule_name}",  None)
            if detect is None or apply is None:
                report.errors.append(f"rule {rule_name!r} in bypasses.yaml but no detect/apply in rules.py")
                continue

            # Filter out per-engine keys before passing as kwargs.
            kwargs = {k: v for k, v in rule_params.items() if k not in ("enabled", "action")}
            action_str = rule_params.get("action", rule_name)

            for ent in list(ontology.entities):
                if getattr(ent, "_drop", False):
                    continue  # already marked
                try:
                    hit = detect(ent, profile, conn, **kwargs)
                except Exception as e:
                    report.errors.append(f"{rule_name} detect on {ent.name}: {type(e).__name__}: {e}")
                    continue
                if not hit:
                    continue
                try:
                    desc = apply(ent, ontology, action_str, **kwargs)
                except Exception as e:
                    report.errors.append(f"{rule_name} apply on {ent.name}: {type(e).__name__}: {e}")
                    continue
                report.actions.append(BypassAction(rule=rule_name, target=ent.name, description=desc))

    # Drop marked entities + prune edges referencing them.
    kept: list = []
    dropped_names: set[str] = set()
    for ent in ontology.entities:
        if getattr(ent, "_drop", False):
            dropped_names.add(ent.name)
            report.dropped_entities.append(ent.name)
        else:
            kept.append(ent)
    ontology.entities = kept

    if dropped_names:
        kept_edges = []
        for edge in ontology.edges:
            if edge.from_entity in dropped_names or edge.to_entity in dropped_names:
                report.dropped_edges.append(edge.name)
            else:
                kept_edges.append(edge)
        ontology.edges = kept_edges

    # Strip the temporary tagging attributes.
    for ent in ontology.entities:
        for k in ("_mission", "_drop"):
            if hasattr(ent, k):
                try: delattr(ent, k)
                except AttributeError: pass

    return ontology, report
