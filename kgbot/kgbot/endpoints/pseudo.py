"""PseudoEndpoints — the stand-in for the external KG endpoints.

Backed by your REAL profile.json shapes (mydb / mydb) so that guardrail
generation and every test exercise realistic data, not invented blobs. When
your friend's whitelisted endpoints are ready (Week 11), swap this for
RemoteEndpoints in one config line ([kg].mode = "remote").

No GPU and no database connection are needed to run this.
"""

from __future__ import annotations

import json
from pathlib import Path

from kgbot.endpoints.base import (
    Card, Catalog, Profile, Result, Subgraph, Watermark,
)


class PseudoEndpoints:
    def __init__(self, ontologies_root: str):
        self.root = Path(ontologies_root)

    # --- metadata / profile ---------------------------------------------
    def _profile_path(self, db: str) -> Path:
        return self.root / db / "profile.json"

    def get_schema_profile(self, db: str) -> Profile:
        p = self._profile_path(db)
        if not p.exists():
            raise FileNotFoundError(f"pseudo profile not found: {p}")
        prof = Profile.from_json(json.loads(p.read_text()))
        # Optional: enrich with adaptive-kg's ontology.yaml descriptions.
        # Same code path PostgresEndpoints uses — kept in postgres module to
        # avoid duplicating the import-guarded helper.
        from kgbot.endpoints.postgres import _enrich_with_ontology
        _enrich_with_ontology(prof, self.root / db / "ontology.yaml")
        return prof

    def capabilities(self, db: str) -> dict:
        # Pseudo backend: SQL + lexical only (no real pgvector/AGE until remote).
        return {"backend": "pseudo", "sql": True, "lexical": True,
                "vector": False, "graph": False}

    def get_metadata(self, db: str) -> Catalog:
        prof = self.get_schema_profile(db)
        return Catalog(db=db, entities=[t.table or t.name for t in prof.tables], edges=[])

    def column_catalog(self, db: str) -> dict:
        prof = self.get_schema_profile(db)
        return {(t.table or t.name): [c.name for c in t.columns] for t in prof.tables}

    def get_freshness(self, db: str) -> Watermark:
        return Watermark(data_start=None, data_end=None, built_at="pseudo (no live KG)")

    # --- query tunnels (synthetic, shape-accurate) ----------------------
    def query_sql(self, db: str, sql: str) -> Result:
        """No live DB in pseudo mode: synthesize a small deterministic result
        from the first table's sample_values so the gateway + formatter can run
        end-to-end. Replaced by a real SELECT when RemoteEndpoints lands."""
        prof = self.get_schema_profile(db)
        if not prof.tables:
            return Result(columns=[], rows=[], elapsed_ms=1)
        t = prof.tables[0]
        cols = [c.name for c in t.columns[:5]] or ["value"]
        # zip sample_values column-wise into up to 3 synthetic rows
        sample_cols = [c.sample_values[:3] for c in t.columns[:5]]
        nrows = min([len(s) for s in sample_cols if s] or [1])
        rows = [tuple(sc[i] if i < len(sc) else None for sc in sample_cols)
                for i in range(min(nrows, 3))]
        return Result(columns=cols, rows=rows, truncated=False, elapsed_ms=1)

    def get_skills(self, db: str) -> str:
        return ""

    def get_code_glossary(self, db: str) -> dict:
        return {}

    def get_table_rows(self, db: str) -> dict:
        return {}

    def get_sparse_columns(self, db: str, threshold: float = 0.5) -> dict:
        return {}

    def search_semantic(self, db: str, text: str, k: int = 8, *, tier: int = 1) -> list[Card]:
        prof = self.get_schema_profile(db)
        cards = []
        for t in prof.tables[:k]:
            preview = ", ".join(c.name for c in t.columns[:8])
            cards.append(Card(
                db=db, uid=f"pseudo:{t.name}", label=(t.table or t.name),
                text=f"[pseudo card] {t.name} — columns: {preview}", rank=1.0,
            ))
        return cards[:k]

    def search_cards(self, db: str, text: str, query_vec: str | None, k: int = 8,
                     *, tier: int = 1, mode: str = "hybrid") -> list[Card]:
        # Pseudo mode has no embeddings — always lexical (the graceful floor).
        return self.search_semantic(db, text, k, tier=tier)

    def traverse_graph(self, db: str, start_uid: str, pattern: str, max_hops: int = 2) -> Subgraph:
        # No AGE graph in pseudo mode; return an empty, well-formed subgraph.
        return Subgraph(nodes=[{"uid": start_uid}], edges=[])
