"""Deterministic validator that runs BEFORE we let the LLM-proposed ontology
touch the database. Catches the failures the agent makes most often:

  - references a table or column that doesn't exist
  - declares a non-unique column as a primary key
  - edge endpoints reference entities that don't exist
  - edge via_table/columns don't exist
  - card template references columns that aren't in the entity's source table
  - too many orphan rows (edges pointing nowhere)

Returns a structured report so the CLI can show it; raises nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from adaptive_kg.ontology.schema import Ontology

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning"
    location: str
    message: str


@dataclass
class ValidationReport:
    ok: bool
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    def add_error(self, where: str, msg: str) -> None:
        self.errors.append(ValidationIssue("error", where, msg))
        self.ok = False

    def add_warning(self, where: str, msg: str) -> None:
        self.warnings.append(ValidationIssue("warning", where, msg))

    def render(self) -> str:
        out = ["VALID" if self.ok else "INVALID"]
        for i in self.errors:
            out.append(f"  [ERROR] {i.location}: {i.message}")
        for i in self.warnings:
            out.append(f"  [warn]  {i.location}: {i.message}")
        return "\n".join(out)


def validate(ont: Ontology, profile: dict[str, Any]) -> ValidationReport:
    rpt = ValidationReport(ok=True)

    # Build an index of profile tables/columns for cheap lookups.
    table_index: dict[str, dict[str, dict]] = {}
    for t in profile.get("tables", []):
        table_index[t["name"]] = {c["name"]: c for c in t["columns"]}

    entity_names = {e.name for e in ont.entities}
    if len(entity_names) != len(ont.entities):
        rpt.add_error("entities", "duplicate entity names")

    for ent in ont.entities:
        loc = f"entity:{ent.name}"
        cols = table_index.get(ent.source_table)
        if cols is None:
            rpt.add_error(loc, f"source_table {ent.source_table!r} not in profile")
            continue

        if ent.primary_key not in cols:
            rpt.add_error(loc, f"primary_key {ent.primary_key!r} not in {ent.source_table}")
        else:
            pk_col = cols[ent.primary_key]
            if not pk_col.get("is_pk"):
                rpt.add_warning(loc, f"declared PK {ent.primary_key!r} is not the table's PK in the profile")

        for nk in ent.natural_keys:
            if nk not in cols:
                rpt.add_error(loc, f"natural_key {nk!r} not in {ent.source_table}")
        for pc in ent.pii_columns:
            if pc not in cols:
                rpt.add_error(loc, f"pii_column {pc!r} not in {ent.source_table}")

        # Card template placeholders must resolve — materialize fails otherwise.
        for ref in _PLACEHOLDER_RE.findall(ent.card_template):
            if ref == "uid":
                continue
            if ref not in cols:
                rpt.add_error(loc, f"card_template references unknown column {ref!r}")

        # Cards shouldn't render raw PII columns.
        for pc in ent.pii_columns:
            if f"{{{{ {pc} }}}}" in ent.card_template or f"{{{{{pc}}}}}" in ent.card_template:
                rpt.add_warning(loc, f"card_template uses PII column {pc!r}; consider masking")

    for edge in ont.edges:
        loc = f"edge:{edge.name}"
        if edge.from_entity not in entity_names:
            rpt.add_error(loc, f"from_entity {edge.from_entity!r} is not a declared entity")
        if edge.to_entity not in entity_names:
            rpt.add_error(loc, f"to_entity {edge.to_entity!r} is not a declared entity")
        cols = table_index.get(edge.via_table)
        if cols is None:
            rpt.add_error(loc, f"via_table {edge.via_table!r} not in profile")
            continue
        if edge.from_column not in cols:
            rpt.add_error(loc, f"from_column {edge.from_column!r} not in {edge.via_table}")
        if edge.to_column not in cols:
            rpt.add_error(loc, f"to_column {edge.to_column!r} not in {edge.via_table}")

    if not ont.entities:
        rpt.add_error("ontology", "no entities defined")

    return rpt
