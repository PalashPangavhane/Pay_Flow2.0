"""The KG endpoint contract — the ONE seam between the chatbot and the KG.

Both PseudoEndpoints (now) and RemoteEndpoints (your friend's whitelisted
external server, Week 11) implement this Protocol. The gateway's guards wrap
whichever backend is configured, so enforcement never depends on the backend
being real.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Column:
    name: str
    type: str = "text"
    nullable: bool = True
    null_frac: float | None = None
    is_pk: bool = False
    fk: Any = None
    sample_values: list = field(default_factory=list)
    pii: dict | None = None


@dataclass
class Table:
    name: str                 # qualified, e.g. "public.bva"
    schema: str = ""
    table: str = ""
    columns: list[Column] = field(default_factory=list)
    row_count: int | None = None


@dataclass
class EntityMeta:
    """Descriptions adaptive-kg's `akg propose` wrote into ontology.yaml.

    These don't live in profile.json — they're the LLM-authored business
    semantics ('attendance is text-categorical, use COUNT FILTER not SUM').
    Threaded into kgbot's text-to-SQL system prompt to prevent the model
    from re-discovering them at runtime (or worse, getting them wrong)."""
    name: str                  # PascalCase, e.g. "Attendance"
    snake: str                 # snake_case slug, matches entity_<snake>
    source_table: str          # original schema.table (e.g. public.cm_attendances)
    description: str = ""
    card_template: str = ""
    natural_keys: list[str] = field(default_factory=list)
    # Richer briefing authored by adaptive-kg's dossier pass: what the entity
    # represents, key columns, typical questions, pitfalls. Free text (the
    # generator formats it); kgbot renders it under the entity in the scoped
    # schema doc. Empty when the dossier pass hasn't run for this DB.
    dossier: str = ""


@dataclass
class EdgeMeta:
    name: str                  # UPPER_SNAKE verb, e.g. "ENROLLED_IN"
    from_entity: str           # PascalCase, e.g. "Person"
    to_entity: str             # PascalCase, e.g. "Batch"
    via_table: str = ""
    from_column: str = ""
    to_column: str = ""
    description: str = ""


@dataclass
class PathHop:
    """One hop in a multi-hop relationship path (see GraphPath). Carries the
    edge's canonical endpoints + a forward flag so the JOIN direction can be
    rendered unambiguously."""
    edge: str                  # UPPER_SNAKE verb
    from_entity: str           # canonical edge endpoint (PascalCase)
    to_entity: str             # canonical edge endpoint (PascalCase)
    forward: bool = True       # True: path traverses from_entity -> to_entity


@dataclass
class GraphPath:
    """A pre-computed multi-hop path between two entities — a ready JOIN
    template authored by adaptive-kg's graph-path pass. kgbot renders the
    relevant ones (endpoints in scope) into the schema doc so the model picks
    a join chain instead of inventing one."""
    from_entity: str
    to_entity: str
    hops: list[PathHop] = field(default_factory=list)
    purpose: str = ""


@dataclass
class Profile:
    """The schema/profile a guardrail generator reads. The single most
    important thing the external endpoint must expose (besides querying)."""
    db_name: str
    source_schema: str = "public"
    n_tables: int = 0
    tables: list[Table] = field(default_factory=list)
    # Optional enrichment from adaptive-kg's ontology.yaml. Empty when
    # the file is absent (e.g. synthetic test DBs, pre-adaptive-kg datasets).
    entity_meta: list[EntityMeta] = field(default_factory=list)
    edge_meta: list[EdgeMeta] = field(default_factory=list)
    graph_paths: list[GraphPath] = field(default_factory=list)

    @classmethod
    def from_json(cls, d: dict) -> "Profile":
        tables = []
        for t in d.get("tables", []):
            cols = [
                Column(
                    name=c["name"], type=c.get("type", "text"), nullable=c.get("nullable", True),
                    null_frac=c.get("null_frac"), is_pk=c.get("is_pk", False), fk=c.get("fk"),
                    sample_values=c.get("sample_values", []) or [], pii=c.get("pii"),
                )
                for c in t.get("columns", [])
            ]
            tables.append(Table(
                name=t["name"], schema=t.get("schema", ""), table=t.get("table", ""),
                columns=cols, row_count=t.get("row_count"),
            ))
        return cls(
            db_name=d.get("db_name", "?"), source_schema=d.get("source_schema", "public"),
            n_tables=d.get("n_tables", len(tables)), tables=tables,
        )

    def entity_meta_by_snake(self, snake: str) -> "EntityMeta | None":
        """Lookup matching kgbot's `entity_<snake>` table-name convention."""
        for em in self.entity_meta:
            if em.snake == snake:
                return em
        return None

    def edges_from_snake(self, snake: str) -> list["EdgeMeta"]:
        """All edges whose from_entity matches this entity (by snake_case)."""
        from kgbot.ontology_loader import _snake
        return [e for e in self.edge_meta if _snake(e.from_entity) == snake]


@dataclass
class Result:
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    truncated: bool = False
    elapsed_ms: int = 0
    refused: bool = False
    reason: str = ""
    refused_kind: str = ""    # "" | "execution" (retryable) | "policy" (never retry)


@dataclass
class Card:
    db: str
    uid: str
    label: str
    text: str
    rank: float = 0.0


@dataclass
class Watermark:
    data_start: str | None = None
    data_end: str | None = None
    built_at: str | None = None

    def render(self) -> str:
        bits = []
        if self.data_start or self.data_end:
            bits.append(f"data covers {self.data_start or '?'} to {self.data_end or '?'}")
        if self.built_at:
            bits.append(f"KG built: {self.built_at}")
        return " · ".join(bits)


@dataclass
class Catalog:
    db: str
    entities: list[str] = field(default_factory=list)
    edges: list[str] = field(default_factory=list)


@dataclass
class Subgraph:
    nodes: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)


@runtime_checkable
class KGEndpoints(Protocol):
    def capabilities(self, db: str) -> dict: ...
    def get_schema_profile(self, db: str) -> Profile: ...
    def column_catalog(self, db: str) -> dict: ...   # {table_name: [columns]}
    def query_sql(self, db: str, sql: str) -> Result: ...
    def search_semantic(self, db: str, text: str, k: int = 8, *, tier: int = 1) -> list[Card]: ...
    def search_cards(self, db: str, text: str, query_vec: str | None, k: int = 8,
                     *, tier: int = 1, mode: str = "hybrid") -> list[Card]: ...
    def traverse_graph(self, db: str, start_uid: str, pattern: str, max_hops: int = 2) -> Subgraph: ...
    def get_metadata(self, db: str) -> Catalog: ...
    def get_freshness(self, db: str) -> Watermark: ...
