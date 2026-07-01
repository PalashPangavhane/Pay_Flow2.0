"""Tests for SEMANTIC schema scoping — scope_schema_doc ranking entities by
cosine over entity vectors (built from name+description+dossier), with 1-hop
graph expansion and graceful lexical fallback. No embedder needed: vectors are
passed in directly."""
from __future__ import annotations

import unittest

from kgbot.orchestrator.context_builder import _cosine, scope_schema_doc


def _catalog():
    # 4 entities + an edge Opening<->Employer
    return {
        "entity_opening": ["uid", "role"],
        "entity_employer": ["uid", "name"],
        "entity_attendance": ["uid", "present"],
        "entity_course": ["uid", "title"],
        "edge_opening_at_employer": ["from_id", "to_id"],
    }


# orthogonal unit vectors so cosine ranking is unambiguous
VECS = {
    "Opening":    [1.0, 0.0, 0.0],
    "Employer":   [0.0, 0.0, 1.0],
    "Attendance": [0.0, 1.0, 0.0],
    "Course":     [0.3, 0.3, 0.3],   # distinct DIRECTION (cosine is direction-only)
}
EDGES = {"edge_opening_at_employer": ("Opening", "Employer")}


class TestVectorScope(unittest.TestCase):
    def test_cosine_basic(self):
        self.assertAlmostEqual(_cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(_cosine([1, 0], [0, 1]), 0.0)
        self.assertEqual(_cosine([0, 0], [1, 1]), 0.0)   # zero vector → 0, no div error

    def test_ranks_by_cosine_not_tokens(self):
        # question vector closest to Opening; the WORD "openings" is absent, so
        # lexical would score differently — this proves cosine drove it.
        scope = scope_schema_doc(
            "where can people earn money",      # no entity name appears literally
            catalog=_catalog(), edge_endpoints=EDGES,
            entity_vectors=VECS, question_vector=[0.95, 0.0, 0.1], max_entities=2)
        self.assertFalse(scope.fail_open)
        self.assertIn("semantic scope", scope.rationale)
        self.assertEqual(scope.entity_names[0], "Opening")     # top by cosine
        self.assertEqual(scope.focus_entities[0], "Opening")

    def test_irrelevant_leaf_neighbor_dropped(self):
        # Opening is the only chosen entity; Employer is a 1-hop LEAF whose vector
        # is orthogonal to the question (cosine 0). With the cosine floor it must
        # be dropped — that's the dense-graph tightening.
        scope = scope_schema_doc(
            "jobs", catalog=_catalog(), edge_endpoints=EDGES,
            entity_vectors=VECS, question_vector=[1.0, 0.0, 0.0], max_entities=1)
        self.assertEqual(scope.focus_entities, ["Opening"])
        self.assertNotIn("Employer", scope.entity_names)        # leaf dropped by floor

    def test_bridge_neighbor_kept_despite_low_cosine(self):
        # X bridges two chosen entities (A and B) but has a far-off vector;
        # C is a mere leaf off A. X must be KEPT (dropping it breaks the A–B join
        # path); C must be dropped.
        cat = {
            "entity_a": ["uid"], "entity_b": ["uid"],
            "entity_x": ["uid"], "entity_c": ["uid"],
            "edge_a_to_x": ["f", "t"], "edge_x_to_b": ["f", "t"], "edge_a_to_c": ["f", "t"],
        }
        vecs = {"A": [1.0, 0.0, 0.0], "B": [0.9, 0.1, 0.0],
                "X": [0.0, 1.0, 0.0], "C": [0.0, 0.0, 1.0]}
        edges = {"edge_a_to_x": ("A", "X"), "edge_x_to_b": ("X", "B"),
                 "edge_a_to_c": ("A", "C")}
        scope = scope_schema_doc(
            "q", catalog=cat, edge_endpoints=edges,
            entity_vectors=vecs, question_vector=[1.0, 0.0, 0.0], max_entities=2)
        self.assertEqual(set(scope.focus_entities), {"A", "B"})
        self.assertIn("X", scope.entity_names)      # bridge kept regardless of cosine
        self.assertNotIn("C", scope.entity_names)   # leaf dropped by floor

    def test_falls_back_to_lexical_without_vectors(self):
        # no vectors → lexical path (token "course" names the Course entity)
        scope = scope_schema_doc(
            "how many course", catalog=_catalog(), edge_endpoints=EDGES,
            entity_vectors=None, question_vector=None)
        self.assertNotIn("semantic scope", scope.rationale)
        self.assertIn("Course", scope.entity_names)

    def test_falls_back_when_question_vector_missing(self):
        # vectors present but embedder failed on the question → lexical
        scope = scope_schema_doc(
            "how many course", catalog=_catalog(), edge_endpoints=EDGES,
            entity_vectors=VECS, question_vector=None)
        self.assertNotIn("semantic scope", scope.rationale)


if __name__ == "__main__":
    unittest.main()
