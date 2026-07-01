"""Pydantic models for the generated ontology.

This is the contract between the LLM proposer, the deterministic validator,
and the SQL generator. If you want to change what an ontology looks like,
change it here first.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


_PASCAL_RE = re.compile(r"^[A-Z][A-Za-z0-9]*$")
_SNAKE_UPPER_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_QUALIFIED_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*$")


class Entity(BaseModel):
    name: str
    source_table: str
    primary_key: str
    natural_keys: list[str] = Field(default_factory=list)
    pii_columns: list[str] = Field(default_factory=list)
    description: str = ""
    card_template: str
    # Richer per-entity briefing authored by the dossier pass (pass 8): what
    # the entity represents in plain language, its key columns + kinds, the
    # entities it connects to, typical questions, and query pitfalls. Consumed
    # by kgbot's scoped schema_doc so the chatbot doesn't re-derive semantics
    # at runtime. Free text; empty until the dossier pass runs.
    dossier: str = ""
    # How the uid column is computed in materialize.
    #   "pk"        = sha256(label || primary_key)   — old default; collides on non-unique PKs
    #   "synthetic" = sha256(label || primary_key || row_number()) — robust to dupes
    # Bypass engine (L1) sets this to "synthetic" when it detects duplicate PKs.
    uid_strategy: str = "pk"
    # Set to True by bypasses to mark for removal post-pass.
    model_config = {"extra": "ignore"}

    @field_validator("primary_key", mode="before")
    @classmethod
    def _coerce_pk(cls, v):
        """LLMs sometimes emit primary_key as a list (`['funder_id']`) or `[]`
        instead of a string — coerce to the single-column string the schema
        expects (first element, or "" when empty) rather than dropping the whole
        entity. Without this, valid dimension/fact entities are silently lost."""
        if isinstance(v, (list, tuple)):
            return str(v[0]) if v else ""
        return v

    @field_validator("name")
    @classmethod
    def _pascal(cls, v: str) -> str:
        if not _PASCAL_RE.match(v):
            raise ValueError(f"entity name must be PascalCase, got {v!r}")
        return v

    @field_validator("source_table")
    @classmethod
    def _qualified(cls, v: str) -> str:
        if not _QUALIFIED_RE.match(v):
            raise ValueError(f"source_table must be schema.table, got {v!r}")
        return v


class Edge(BaseModel):
    name: str
    from_entity: str
    to_entity: str
    via_table: str
    from_column: str
    to_column: str
    description: str = ""
    # Polymorphic association support: when set, the edge's via_table is filtered
    # to rows where <type_filter_column> = <type_filter_value> (e.g. an Address
    # row joins Person only when addressable_type = 'Profile'). Empty for normal
    # FK edges.
    type_filter_column: str = ""
    type_filter_value: str = ""

    @field_validator("name")
    @classmethod
    def _snake(cls, v: str) -> str:
        if not _SNAKE_UPPER_RE.match(v):
            raise ValueError(f"edge name must be UPPER_SNAKE, got {v!r}")
        return v

    @field_validator("from_entity", "to_entity")
    @classmethod
    def _pascal_endpoint(cls, v: str) -> str:
        if not _PASCAL_RE.match(v):
            raise ValueError(f"edge endpoint must be PascalCase entity name, got {v!r}")
        return v

    @field_validator("via_table")
    @classmethod
    def _qualified(cls, v: str) -> str:
        if not _QUALIFIED_RE.match(v):
            raise ValueError(f"via_table must be schema.table, got {v!r}")
        return v


class PathHop(BaseModel):
    """One hop in a multi-hop relationship path. Carries the edge's CANONICAL
    endpoints (for materialized table-name derivation) plus a `forward` flag
    saying which way the path traverses it. The entity arrived-at is to_entity
    when forward else from_entity — the consumer (kgbot) uses this to emit the
    correct from_uid/to_uid join direction."""
    edge: str           # UPPER_SNAKE edge verb
    from_entity: str    # canonical edge endpoint
    to_entity: str      # canonical edge endpoint
    forward: bool = True  # True: traverse from_entity -> to_entity


class GraphPath(BaseModel):
    """A pre-computed multi-hop path between two entities — a ready JOIN
    template the chatbot picks instead of inventing the join chain. Generated
    deterministically by pass 9 from the finalized edge graph."""
    from_entity: str
    to_entity: str
    hops: list[PathHop] = Field(default_factory=list)
    purpose: str = ""


class Ontology(BaseModel):
    mission: str = ""
    entities: list[Entity] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    graph_paths: list[GraphPath] = Field(default_factory=list)
    notes: str = ""

    def entity_by_name(self, name: str) -> Entity | None:
        for e in self.entities:
            if e.name == name:
                return e
        return None


def load(path: Path) -> Ontology:
    return Ontology.model_validate(yaml.safe_load(path.read_text()))


def save(ont: Ontology, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(ont.model_dump(mode="json"), sort_keys=False))
