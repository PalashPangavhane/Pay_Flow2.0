"""Per-rule implementations. Each rule is a pair:
    detect_<name>(entity, profile, conn) -> bool | dict
    apply_<name>(entity, ontology, action, **params) -> str   # action description

The engine looks up `detect_<name>` and `apply_<name>` by rule_name.

When adding a new bypass:
  1. Append a `detect_<name>` and `apply_<name>` here
  2. Add the rule's block to conf/bypasses.yaml
  3. Done. Engine wires them automatically.
"""

from __future__ import annotations

import re
from typing import Any

import psycopg

from adaptive_kg.ontology.schema import Entity, Ontology


# ─── helpers ────────────────────────────────────────────────────────────

def _table_in_profile(profile: dict[str, Any], qualified: str) -> dict | None:
    for t in profile.get("tables", []):
        if t["name"] == qualified:
            return t
    return None


def _short_table(qualified: str) -> str:
    return qualified.split(".", 1)[1] if "." in qualified else qualified


# ─── pk_not_unique ──────────────────────────────────────────────────────

def detect_pk_not_unique(
    entity: Entity,
    profile: dict[str, Any],
    conn: psycopg.Connection,
) -> bool:
    """True if the declared primary_key column has duplicate values in the
    source. Cheap: one COUNT(DISTINCT pk) vs COUNT(*) query."""
    table = entity.source_table
    pk = entity.primary_key
    schema, tbl = table.split(".", 1)
    with conn.cursor() as cur:
        try:
            cur.execute(f'SELECT count(*), count(DISTINCT "{pk}") FROM "{schema}"."{tbl}"')
            total, distinct = cur.fetchone()
        except psycopg.Error:
            conn.rollback()
            return False  # can't tell → don't bypass
    if total == 0:
        return False  # empty table; different rule handles it
    return distinct < total


def apply_pk_not_unique(
    entity: Entity,
    ontology: Ontology,
    action: str,
    **params: Any,
) -> str:
    entity.uid_strategy = "synthetic"
    return f"set uid_strategy=synthetic on {entity.name} (PK '{entity.primary_key}' has duplicates)"


# ─── empty_table ────────────────────────────────────────────────────────

def detect_empty_table(
    entity: Entity,
    profile: dict[str, Any],
    conn: psycopg.Connection,
) -> bool:
    """True if the source table has zero rows. Use exact count, not reltuples,
    because a freshly-loaded table may not have ANALYZE run yet."""
    schema, tbl = entity.source_table.split(".", 1)
    with conn.cursor() as cur:
        try:
            cur.execute(f'SELECT count(*) FROM "{schema}"."{tbl}"')
            (n,) = cur.fetchone()
        except psycopg.Error:
            conn.rollback()
            return False
    return n == 0


def apply_empty_table(
    entity: Entity,
    ontology: Ontology,
    action: str,
    **params: Any,
) -> str:
    # Mark for removal; engine drops it from the ontology after iteration.
    entity._drop = True  # type: ignore[attr-defined]
    return f"removed {entity.name} (source table {entity.source_table} is empty)"


# ─── audit_log_table ────────────────────────────────────────────────────

_DEFAULT_AUDIT_REGEX = r"_(audit|log|history|archive|deleted|tmp|temp|backup)(s)?$"


def detect_audit_log_table(
    entity: Entity,
    profile: dict[str, Any],
    conn: psycopg.Connection,
    name_regex: str = _DEFAULT_AUDIT_REGEX,
    mission_overrides: list[str] | None = None,
    **_params: Any,
) -> bool:
    """True if the source table name matches an audit/log-shaped regex AND
    the mission text doesn't mention auditing.

    We don't pass the mission text through the detector signature in this
    minimal pass — instead we read it off the ontology object the rule
    runs on. The engine sets `entity._mission = ontology.mission` on each
    entity at run time (cheap, avoids changing the engine signature)."""
    mission = (getattr(entity, "_mission", "") or "").lower()
    if mission_overrides:
        for kw in mission_overrides:
            if kw.lower() in mission:
                return False
    return bool(re.search(name_regex, _short_table(entity.source_table), re.IGNORECASE))


def apply_audit_log_table(
    entity: Entity,
    ontology: Ontology,
    action: str,
    **params: Any,
) -> str:
    entity._drop = True  # type: ignore[attr-defined]
    return f"removed {entity.name} (audit/log-shaped table {entity.source_table})"


# ─── wide_table_split (config-only — actual logic lives in multipass.py pass2) ──
# The detect/apply pair here is intentionally a no-op. We keep `wide_table_split`
# in `bypasses.yaml` so it shows up in the rule inventory AND so multipass.py
# can read its threshold + enabled flag — but the engine never needs to mutate
# the ontology for it (the splitting happens DURING pass 2, not after).
def detect_wide_table_split(entity, profile, conn, **_params):
    return False

def apply_wide_table_split(entity, ontology, action, **_params):
    return "no-op (logic in multipass.py)"


# ─── composite_primary_key ──────────────────────────────────────────────

def detect_composite_primary_key(entity, profile, conn, **_params):
    """True if the declared primary_key is a comma-separated list (LLM-emitted
    composite PK). Materialize can't quote those as single identifiers."""
    return "," in (entity.primary_key or "")


def apply_composite_primary_key(entity, ontology, action, **_params):
    """Simplify to the first listed column + flip to synthetic uid.
    The first column alone is almost never unique, so synthetic_uid is the
    right backstop."""
    original = entity.primary_key
    parts = [p.strip() for p in original.split(",") if p.strip()]
    first = parts[0] if parts else entity.primary_key
    entity.primary_key = first
    entity.uid_strategy = "synthetic"
    return f"composite PK on {entity.name} {original!r} → first col {first!r} + uid_strategy=synthetic"
