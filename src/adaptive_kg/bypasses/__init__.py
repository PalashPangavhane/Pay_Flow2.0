"""L1 bypass cookbook.

Loads conf/bypasses.yaml, runs every enabled rule against a (ontology, profile,
db_connection) triple, and returns a mutated Ontology + a report of every
action taken.

Pipeline integration:
  - Called by `akg bypass <name>` (standalone, idempotent)
  - Auto-invoked by `akg materialize <name>` before SQL generation
  - Optionally auto-invoked by `akg propose <name>` at the end (so the saved
    ontology.yaml already reflects bypasses)

Public API:
  from adaptive_kg.bypasses import apply_all
  ontology, report = apply_all(ontology, profile, db)
"""

from adaptive_kg.bypasses.engine import apply_all, BypassReport

__all__ = ["apply_all", "BypassReport"]
