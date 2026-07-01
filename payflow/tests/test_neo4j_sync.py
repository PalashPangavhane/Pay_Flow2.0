"""Tests for neo4j_sync's pure helpers.

The full sync needs Postgres + Neo4j; those are marked as integration tests
and skipped unless both are reachable. The label/endpoint/property/coerce
helpers are deterministic and unit-testable in isolation — they're the parts
most likely to break silently if the materializer's conventions change.
"""

from __future__ import annotations

import datetime

import pytest

from payflow.sync import neo4j_sync as ns


# ─── label derivation ────────────────────────────────────────────────────


def test_stem_to_pascal():
    """The snake_case stem of an entity table -> PascalCase node label.

    Same rule as age_sync._label_from_entity_table, extracted so it's
    unit-testable in isolation."""
    assert ns._stem_to_pascal("account") == "Account"
    assert ns._stem_to_pascal("transaction") == "Transaction"
    assert ns._stem_to_pascal("batch_assessment") == "BatchAssessment"
    assert ns._stem_to_pascal("beneficiary") == "Beneficiary"


# ─── value coercion ──────────────────────────────────────────────────────


def test_coerce_datetime_to_iso():
    dt = datetime.datetime(2026, 6, 1, 12, 0, tzinfo=datetime.timezone.utc)
    assert ns._coerce(dt) == "2026-06-01T12:00:00+00:00"


def test_coerce_date_to_iso():
    d = datetime.date(2026, 6, 1)
    assert ns._coerce(d) == "2026-06-01"


def test_coerce_none_and_scalars_passthrough():
    assert ns._coerce(None) is None
    assert ns._coerce(42) == 42
    assert ns._coerce("IN") == "IN"


# ─── label sanitization ──────────────────────────────────────────────────


def test_safe_label_strips_non_alnum():
    """The sanitizer must never emit something that breaks Cypher if a weird
    label slips through."""
    assert ns._safe_label("Account") == "Account"
    assert ns._safe_label("Foo-Bar; DROP") == "FooBarDROP"


# ─── batch node merge Cypher shape ───────────────────────────────────────


class _FakeSession:
    """Captures the last Cypher + params so we can assert on the generated
    statement without a real Neo4j."""

    def __init__(self):
        self.calls = []

    def run(self, cypher, **params):
        self.calls.append((cypher, params))


def test_batch_merge_nodes_builds_correct_cypher():
    sess = _FakeSession()
    rows = [{"uid": "abc", "label": "Account", "is_fraud": 1, "source_pk": "7"}]
    n = ns._batch_merge_nodes(sess, "Account", rows)
    assert n == 1
    cypher, params = sess.calls[0]
    assert "MERGE (n:Account {uid: row.uid})" in cypher
    assert "n.label = row.label" in cypher
    assert "n.is_fraud = row.is_fraud" in cypher
    assert params["rows"] == rows


def test_batch_merge_nodes_empty_batch_is_noop():
    sess = _FakeSession()
    assert ns._batch_merge_nodes(sess, "Account", []) == 0
    assert sess.calls == []


def test_batch_merge_rels_resolves_by_uid():
    sess = _FakeSession()
    rows = [{"from_uid": "a", "to_uid": "b", "via_table": "edge_sent_to"}]
    n = ns._batch_merge_rels(sess, "SENT_TO", rows, "Account", "Account")
    assert n == 1
    cypher, _ = sess.calls[0]
    # Neo4j comma-separated MATCH resolves both endpoints by uid constraint.
    assert "MATCH (a:Account {uid: row.from_uid}), (b:Account {uid: row.to_uid})" in cypher
    # Rel type must PRESERVE underscores (SENT_TO, not SENTTO).
    assert "MERGE (a)-[r:SENT_TO]->(b)" in cypher
    assert "SENTTO" not in cypher


def test_safe_rel_type_preserves_underscore():
    """Relationship types keep underscores; node labels don't. This distinction
    matters — SENT_TO mangled to SENTTO would silently break graph queries."""
    assert ns._safe_rel_type("SENT_TO") == "SENT_TO"
    assert ns._safe_rel_type("has_card") == "HAS_CARD"
    assert ns._safe_rel_type("Foo-Bar; DROP") == "FOOBARDROP"


def test_safe_label_strips_underscore():
    """Node labels strip to alnum only (no underscores)."""
    assert ns._safe_label("Account") == "Account"
    assert ns._safe_label("multi_word") == "multiword"


def test_constraint_creation_runs_per_label():
    sess = _FakeSession()
    ns._ensure_constraints(sess, ["Account", "Transaction"])
    assert len(sess.calls) == 2
    assert "REQUIRE n.uid IS UNIQUE" in sess.calls[0][0]
    assert "Account" in sess.calls[0][0]
    assert "Transaction" in sess.calls[1][0]


# ─── report rendering ────────────────────────────────────────────────────


def test_report_render_includes_totals():
    rep = ns.SyncReport(
        schema="akg_payflow",
        node_labels=["Account", "Transaction"],
        rel_types=["SENT_TO"],
        nodes_created={"Account": 100, "Transaction": 500},
        rels_created={"SENT_TO": 600},
    )
    out = rep.render()
    assert "600 nodes total" in out
    assert "600 rels total" in out
    assert "akg_payflow" in out
