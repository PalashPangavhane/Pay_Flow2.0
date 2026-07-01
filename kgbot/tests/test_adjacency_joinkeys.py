"""Unit tests for build_adjacency_join_keys — the exact 1-hop join key for each
adjacent in-scope entity pair (prefers integer FK, else edge-uid), so the model
copies it verbatim instead of guessing a uid=<x>_id type-mismatch that crashes."""
import unittest

from kgbot.orchestrator.context_builder import (
    build_adjacency_join_keys, render_scoped_schema_doc, full_kg_scope)

# Enrollment is a child of Batch via batch_id (FK); Batch<->Trainer only via an edge.
CATALOG = {
    "entity_batch": ["id", "uid", "label", "name"],
    "entity_enrollment": ["id", "uid", "label", "batch_id", "status"],
    "entity_trainer": ["id", "uid", "label", "name"],
}
EDGES = {"edge_batch_led_by_trainer": ("Batch", "Trainer")}


class TestAdjacencyJoinKeys(unittest.TestCase):

    def test_prefers_integer_fk(self):
        out = build_adjacency_join_keys(["Batch", "Enrollment"], {}, CATALOG)
        self.assertEqual(len(out), 1)
        a, b, clause = out[0]
        # child.<parent>_id = parent.id — both integer, never uid/text.
        self.assertEqual(clause, "entity_enrollment.batch_id = entity_batch.id")
        self.assertNotIn("uid", clause)

    def test_edge_uid_fallback_when_no_fk(self):
        out = build_adjacency_join_keys(["Batch", "Trainer"], EDGES, CATALOG)
        self.assertEqual(len(out), 1)
        _, _, clause = out[0]
        self.assertEqual(
            clause,
            "entity_batch.uid = edge_batch_led_by_trainer.from_uid "
            "AND edge_batch_led_by_trainer.to_uid = entity_trainer.uid")

    def test_only_adjacent_pairs(self):
        # Enrollment <-> Trainer share neither an FK nor an edge → no key emitted.
        out = build_adjacency_join_keys(["Enrollment", "Trainer"], EDGES, CATALOG)
        self.assertEqual(out, [])

    def test_banned_fk_column_skipped(self):
        out = build_adjacency_join_keys(["Batch", "Enrollment"], {}, CATALOG,
                                        banned={"batch_id"})
        self.assertEqual(out, [])    # FK col banned → don't synthesize a join on it

    def test_rendered_into_schema_doc(self):
        cat = CATALOG
        scope = full_kg_scope(cat)
        keys = build_adjacency_join_keys(scope.entity_names, EDGES, cat)
        doc = render_scoped_schema_doc(scope, catalog=cat, banned=set(),
                                       direct_join_keys=keys, db_name="x")
        self.assertIn("Direct join keys", doc)
        self.assertIn("entity_enrollment.batch_id = entity_batch.id", doc)


if __name__ == "__main__":
    unittest.main()
