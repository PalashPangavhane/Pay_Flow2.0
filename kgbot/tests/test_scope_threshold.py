"""Guard tests for the full-KG vs per-question-scoping threshold.

Background (measured 2026-06-15): scoping the schema_doc on a mid-size KG cut
end-to-end multi-step turn latency ~1.7x while holding correctness (85/89 vs the
full-KG 86/89 regression baseline — within run-to-run noise, no new failure
class). So FULL_KG_MAX_ENTITIES was lowered from 120 to a small default; anything
beyond a tiny demo KG now uses scope_schema_doc instead of conveying the whole
graph every turn.

These tests pin that behavior so it can't silently regress back to always-full:
  - the default threshold stays small (and is env-overridable for rollback),
  - scoping a real-size catalog yields a strict subset for a targeted question,
  - scoping FAILS OPEN (returns the full catalog) when the heuristic is
    uncertain — the safety property that makes trimming non-lossy.
"""
from __future__ import annotations

import importlib
import os
import unittest

from kgbot.orchestrator import context_builder as cb
from kgbot.orchestrator.context_builder import (
    FULL_KG_MAX_ENTITIES, full_kg_scope, scope_schema_doc,
)


def _catalog(n_entities: int) -> dict:
    """Synthetic catalog: n entity_ tables + a couple of edges between them."""
    cat = {f"entity_thing{i}": ["id", "name", "value"] for i in range(n_entities)}
    cat["edge_thing0_thing1"] = ["from_id", "to_id"]
    cat["edge_thing1_thing2"] = ["from_id", "to_id"]
    return cat


class TestScopeThreshold(unittest.TestCase):
    def test_default_threshold_is_small(self):
        # The whole point of the redesign: do NOT convey 120-entity KGs in full.
        # A regression back to 120 (or removal of the lowering) should fail here.
        self.assertLessEqual(
            FULL_KG_MAX_ENTITIES, 40,
            "FULL_KG_MAX_ENTITIES regressed to a large value — mid-size KGs "
            "would convey the whole graph every turn (the slow path we fixed).",
        )

    def test_env_override_respected(self):
        # Operators must be able to restore the old always-full behavior.
        prev = os.environ.get("KGBOT_FULL_KG_MAX_ENTITIES")
        try:
            os.environ["KGBOT_FULL_KG_MAX_ENTITIES"] = "999"
            importlib.reload(cb)
            self.assertEqual(cb.FULL_KG_MAX_ENTITIES, 999)
        finally:
            if prev is None:
                os.environ.pop("KGBOT_FULL_KG_MAX_ENTITIES", None)
            else:
                os.environ["KGBOT_FULL_KG_MAX_ENTITIES"] = prev
            importlib.reload(cb)  # restore module to the ambient default

    def test_midsize_kg_exceeds_threshold(self):
        # A 38-entity KG (mydb's size) must land on the scoping path,
        # not the full-KG path — this is exactly the case the probe validated.
        n = 38
        self.assertFalse(
            0 < n <= FULL_KG_MAX_ENTITIES,
            "a 38-entity KG should use scope_schema_doc, not full_kg_scope",
        )

    def test_scoping_yields_strict_subset(self):
        cat = _catalog(38)
        full = full_kg_scope(cat)
        scoped = scope_schema_doc(
            "tell me about thing0 and thing1",
            catalog=cat,
            entity_descriptions={
                "Thing0": "the primary thing0 record",
                "Thing1": "thing1 details",
            },
            edge_endpoints={
                "edge_thing0_thing1": ("Thing0", "Thing1"),
                "edge_thing1_thing2": ("Thing1", "Thing2"),
            },
        )
        self.assertEqual(len(full.entity_tables), 38)
        self.assertLess(
            len(scoped.entity_tables), len(full.entity_tables),
            "scoping a targeted question should trim the entity set",
        )
        # The named entities must survive the trim.
        self.assertIn("Thing0", scoped.entity_names)
        self.assertIn("Thing1", scoped.entity_names)

    def test_scoping_fails_open_when_uncertain(self):
        # No meaningful tokens → return the FULL catalog. This is the safety
        # property: trimming never hides relevant tables when unsure.
        cat = _catalog(38)
        scoped = scope_schema_doc("?????", catalog=cat)
        self.assertTrue(scoped.fail_open)
        self.assertEqual(len(scoped.entity_tables), 38)


if __name__ == "__main__":
    unittest.main()
